"""The practice-run teacher: a larger model that picks from the SAME options as Kinglet.

Used only to make training data. It reads the goal, the steps done, the screen line and the whole candidate
list, plus a screenshot when one is given (a view Kinglet does not get: it helps the teacher tell what state
the screen is in), and answers with one tool call:

    choose(option, text?, reason)      option = a candidate id, or "@wait" / "@stuck" / "@done"

`text` is for an action that takes free text. The teacher copies it from the goal's words and answers
"@stuck" when the goal needs text that has to be composed.

Bring your own model: KINGLET_TEACHER_MODEL is the id of any Amazon Bedrock model that supports tool use
(and images, if you pass screenshots) through the Converse API. KINGLET_TEACHER_EXTRA is an optional JSON
object of extra request fields for that model, for example its reasoning setting. To use another provider,
pass an object with the same `converse(**request)` method.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace

from ..schema import Context
from . import prompt as P
from .loop import Choice


def teacher_model() -> str:
    m = os.environ.get("KINGLET_TEACHER_MODEL", "")
    if not m:
        raise SystemExit("set KINGLET_TEACHER_MODEL to the model that should do the practice tasks")
    return m


def extra_fields() -> dict:
    raw = os.environ.get("KINGLET_TEACHER_EXTRA", "")
    return {"additionalModelRequestFields": json.loads(raw)} if raw else {}


def bedrock_runtime(region: str | None = None):
    import boto3
    from botocore.config import Config
    return boto3.client("bedrock-runtime", region_name=region,
                        config=Config(read_timeout=90, retries={"max_attempts": 3, "mode": "standard"}))


SYSTEM = """You operate a Mac for a person, one step at a time, to reach the goal they said.
Each turn you see: the goal, the steps already done, the front app and window, and the list of things
that can be done right now (each with an id). Pick exactly ONE option with the `choose` tool.

Rules:
- Pick the single next step that gets closest to the goal. Prefer the most direct way: a menu item or an
  on-screen control of the app in front over opening other apps; an app's own search over a web search.
- To type into a field, first make sure the field has focus (click it: the "On screen" text field), then use
  the "Type text" action with `text`; press Return when the field needs it.
- For an action with free text (shown with <slot> after it), give `text`. Copy it from the goal's own words
  when the goal says it (e.g. goal "make a note called groceries" -> text "groceries"). If the goal needs text
  that you would have to compose (write a letter, summarise, reply in your own words), answer "@stuck".
- The goal was spoken, so it has no capitals: an ordinary-looking word can be a name ("play the acquired
  podcast" = the podcast named Acquired; "the daily" = the show The Daily). When a word could be a name of a
  show, app, file, note or person, treat it as that name and search for it.
- To add a new note, sticky, shape or document, use an empty one already in front, else make a new one
  (File > New ...); never type into one that already holds other text.
- To set a date or time field, focus it and type the whole value in one go ("2:00 pm", "9:00 am",
  "dec 23, 2026"), not one segment at a time. New shapes land on top of each other: move a new shape aside (the "Move
  the selected shape" keys) before adding the next one.
- A long menu (fonts) lists items past the screen edge too: pick the item by its name.
- Answer "@done" as soon as the goal is complete on the screen (check the screen; do not do extra steps).
  Only answer "@done" when the screen shows it (the player shows the requested show, the file is in the
  folder); having pressed a button is not enough.
- Answer "@wait" if the screen is still loading or changing.
- Answer "@stuck" if nothing listed can move toward the goal, or the goal needs an account, a sign-in, a
  purchase, or information that is not on this Mac.
- Do not press the same toggle twice: a Play button in a list keeps its label while the episode or song
  plays, so after one press look for a Pause button (or "Controls > Pause" in the menus): if it is there, it
  is playing; pressing Play again would pause it.
- Never send, delete, buy or sign in unless the goal asks for exactly that.
- `reason`: one short sentence."""

TOOL = {"toolSpec": {"name": "choose", "description": "Choose the next step.", "inputSchema": {"json": {
    "type": "object", "properties": {
        "option": {"type": "string", "description": "a candidate id from the list, or @wait / @stuck / @done"},
        "text": {"type": "string", "description": "free text for an action that takes it (else empty)"},
        "reason": {"type": "string"}},
    "required": ["option", "reason"], "additionalProperties": False}}}}


def converse(runtime, waits=(10, 30, 60), **request) -> dict:
    """runtime.converse, waiting out short server errors."""
    for w in (*waits, None):
        try:
            return runtime.converse(**request)
        except Exception as e:
            if w is None or not any(k in str(e) for k in ("InternalServerException", "ServiceUnavailable")):
                raise
            time.sleep(w)


def add_usage(total: dict, reply: dict) -> None:
    u = reply.get("usage") or {}
    total["calls"] = total.get("calls", 0) + 1
    total["input_tokens"] = total.get("input_tokens", 0) + sum(
        int(u.get(k) or 0) for k in ("inputTokens", "cacheWriteInputTokens", "cacheReadInputTokens"))
    total["output_tokens"] = total.get("output_tokens", 0) + int(u.get("outputTokens") or 0)


def content_blocks(text: str, png: bytes | None) -> list[dict]:
    return [{"text": text}] + ([{"image": {"format": "png", "source": {"bytes": png}}}] if png else [])


def tool_input(reply: dict, name: str) -> dict | None:
    for b in ((reply.get("output") or {}).get("message") or {}).get("content") or []:
        tu = b.get("toolUse")
        if tu and tu.get("name") == name:
            inp = tu.get("input") or {}
            return json.loads(inp) if isinstance(inp, str) else inp
    return None


def listing(ctx) -> str:
    lines = [f"{c.id}\t{c.render()}" + (f"\t[{c.tier}]" if c.tier == "final" else "") for c in ctx.candidates]
    lines += [f"{f}\t{P.FIXED_TEXT[f]}" for f in P.FIXED]
    return "\n".join(lines)


def user_text(goal: str, history: list[str], ctx) -> str:
    return (f'Goal: "{goal}"\nDone so far: {P.history_text(history)}\n{ctx.line()}\n\nOptions (id, tab, text):\n'
            + listing(ctx))


class TeacherChooser:
    """runtime: `bedrock_runtime()` or any object with .converse. screenshot() -> PNG bytes or None."""

    def __init__(self, runtime, model: str | None = None, *, screenshot=None, max_tokens: int = 1200,
                 usage: dict | None = None):
        self.runtime, self.model, self.screenshot = runtime, model or teacher_model(), screenshot
        self.max_tokens = max_tokens
        self.usage = usage if usage is not None else {}
        self.last_shown: list[str] = []

    def choose(self, goal: str, history: list[str], ctx: Context) -> Choice:
        t = time.perf_counter()
        self.last_shown = [c.id for c in ctx.candidates]
        png = self.screenshot() if self.screenshot else None
        reply = converse(
            self.runtime, modelId=self.model, system=[{"text": SYSTEM}],
            messages=[{"role": "user", "content": content_blocks(user_text(goal, history, ctx), png)}],
            toolConfig={"tools": [TOOL], "toolChoice": {"any": {}}},
            inferenceConfig={"maxTokens": self.max_tokens}, **extra_fields())
        add_usage(self.usage, reply)
        return replace(parse(reply, ctx), ms=round((time.perf_counter() - t) * 1000, 1), who="teacher")


def parse(reply: dict, ctx: Context) -> Choice:
    """The teacher's tool call -> Choice. An id that is not on the list becomes @stuck (with the reason)."""
    inp = tool_input(reply, "choose")
    if inp is None:
        return Choice(P.STUCK, why="the teacher gave no choice")
    option, why = str(inp.get("option", "")).strip(), str(inp.get("reason", ""))[:300]
    text = str(inp.get("text") or "").strip()
    if option in P.FIXED:
        return Choice(option, why=why)
    cand = ctx.by_id().get(option)
    if cand is None:
        return Choice(P.STUCK, why=f"the teacher chose {option!r}, not on the list: {why}")
    return Choice(option, {cand.slots[0]: text} if text and cand.slots else None, why=why)


JUDGE_SYSTEM = """You check whether a computer task was completed. You get the goal the person said, what a
checker should see when it is done, the steps that were taken, the final screen's list of on-screen items,
and a screenshot of the final screen. Answer with the `verdict` tool: ok = true only if the goal is clearly
complete (nothing missing, nothing extra that the person did not ask for). The goal was SPOKEN: it has no
punctuation or capitals, so text typed from it without them is right (do not ask for a colon or a capital the
person could not have said). A system notification banner or an unrelated dialog left on screen does not make
a task incomplete; judge the app the task is about. The steps taken, where they report a result, count as
evidence together with the screen."""

VERDICT = {"toolSpec": {"name": "verdict", "description": "The verdict.", "inputSchema": {"json": {
    "type": "object", "properties": {"ok": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["ok", "why"], "additionalProperties": False}}}}


def judge(runtime, goal: str, check: str, history: list[str], ctx: Context, png: bytes | None = None,
          model: str | None = None, usage: dict | None = None) -> dict:
    """{"ok", "why"}: did the run complete the goal? `check` says what should be visible when it did."""
    items = "\n".join(c.render() for c in ctx.candidates if c.kind == "element")
    text = (f'Goal: "{goal}"\nWhat should be visible when done: {check}\nSteps taken: {P.history_text(history)}\n'
            f"{ctx.line()}\nOn-screen items:\n{items or '(none)'}")
    reply = converse(runtime, modelId=model or teacher_model(), system=[{"text": JUDGE_SYSTEM}],
                     messages=[{"role": "user", "content": content_blocks(text, png)}],
                     toolConfig={"tools": [VERDICT], "toolChoice": {"tool": {"name": "verdict"}}},
                     inferenceConfig={"maxTokens": 800}, **extra_fields())
    if usage is not None:
        add_usage(usage, reply)
    inp = tool_input(reply, "verdict")
    if inp is None:
        return {"ok": False, "why": "no verdict"}
    return {"ok": bool(inp.get("ok")), "why": str(inp.get("why", ""))[:400]}

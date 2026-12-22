"""Run all three rounds of data generation on the example screens with a scripted stand-in for the models.

  python -m tests.datagen_dry_run OUTPUT_FOLDER

No network and no cost. The "commands" are nonsense words; what this checks is the plumbing: every stage
reads what the one before it wrote, and round 3's set passes its own validation.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

ROLES = ("writer", "checker", "checker2", "complete", "confirm")
WORDS = """amber anchor apple autumn badge bamboo basil beacon birch bramble bridge candle canyon carpet cedar
cherry cinder clover cobalt copper coral cotton cricket dahlia desert ember falcon feather fennel ferry forest
garnet ginger glacier hazel heron indigo island ivory jasmine juniper kettle lantern lemon lilac linen lotus
maple marble meadow mint mosaic nectar nutmeg olive orchid otter pebble pepper pigeon quartz raven ribbon
saffron sage salmon silver sparrow sunset thistle tulip velvet violet walnut willow winter zephyr""".split()
FILLERS = ["please", "thanks", "thank you", "um", "uh okay", "okay thanks", "for me", "if you can", "real quick",
           "um please", "alright thanks", "okay cool", "thanks so much", "uh for me", "if you could please"]

answers: dict[str, dict] = {}        # what each written command means, for the "checkers"


def nonsense(key: str, n: int) -> str:
    h = hashlib.sha256(key.encode()).digest()
    return " ".join(WORDS[b % len(WORDS)] for b in h[:n])


def write_actions(prompt: str) -> str:
    out = []
    for block in prompt.split("\nTARGET id=")[1:]:
        cid = block.split("\n", 1)[0].strip()
        styles = re.search(r"write \d+ commands with styles: (.*)", block).group(1).split(", ")
        slots = re.search(r"\n  slots: (.*?) \(", block)
        commands = []
        for i, style in enumerate(styles):
            key = f"{prompt}|{cid}|{i}"
            text, values = nonsense(key, 5), {}
            if slots:
                values = {name: nonsense(key + name, 2) for name in slots.group(1).split(", ")}
                text = " ".join([text, *values.values()])
            answers[text] = {"answer": [cid], "slots": values}
            commands.append({"style": style, "text": text, "slots": values})
        out.append({"id": cid, "commands": commands})
    return json.dumps({"actions": out})


def write_requests(system: str, prompt: str) -> str:
    if "carry NO request" in system:
        for t in FILLERS:
            answers[t] = {"answer": ["@none"]}
        return json.dumps({"requests": [{"kind": "mixed", "text": t} for t in FILLERS]})
    gold = "@handoff" if "Write hand-off requests" in system or '"handoff"' in system or "Hand-off is for" in system else "@none"
    out = []
    for i in range(int(re.search(r"write (\d+) requests", prompt).group(1))):
        text = nonsense(f"{system}|{prompt}|{i}", 6)
        answers[text] = {"answer": [gold]}
        out.append({"kind": "x", "style": "literal", "text": text})
    return json.dumps({"requests": out})


def disagrees(text: str) -> bool:
    """The second checker reads about one action in ten differently from the writer."""
    return answers[text]["answer"][0][0] != "@" and hashlib.sha256(text.encode()).digest()[-1] < 26


def respond(model: str, system: str, messages: list[dict], params: dict) -> str:
    prompt = messages[0]["content"]
    if model == "writer":
        if '{"skip":' in system:
            return json.dumps({"skip": []})
        return write_actions(prompt) if "TARGET id=" in prompt else write_requests(system, prompt)
    requests = re.findall(r'^(\d+)\. "(.*?)"', prompt, flags=re.M)
    if model == "checker":
        return json.dumps({"answers": [{"n": int(n), **answers[t]} for n, t in requests]})
    if model == "checker2":
        return json.dumps({"answers": [{"n": int(n), **({"answer": ["@handoff"]} if disagrees(t) else answers[t])}
                                       for n, t in requests]})
    if model == "complete":
        return json.dumps({"answers": [{"n": int(n), "also": []} for n, _ in requests]})
    cases = []
    for block in prompt.split("CASE ")[1:]:
        others = re.findall(r"^  (\S+) = ", block.split("other candidates:")[1], flags=re.M)
        cases.append({"n": int(block.split("\n", 1)[0]), "verdicts": [{"id": i, "fully_does_it": False} for i in others]})
    return json.dumps({"cases": cases})


def main(out: str, target: int = 400) -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.environ.update({
        "KINGLET_SCREENS": os.path.join(root, "examples/train/contexts.jsonl"),
        "KINGLET_TEST_SETS": os.path.join(root, "examples/test"), "KINGLET_DATA": out,
        "KINGLET_DATAGEN_MODELS": ",".join(f"{r}={r}" for r in ROLES),
        "KINGLET_DATAGEN_PRICES": json.dumps({r: [0, 0] for r in ROLES})})
    from kinglet.datagen import assemble, check, common, inventory, round2, round3, teacher, write
    common.CACHE_DIR = os.path.join(out, "cache")
    teacher.BedrockTeacher = lambda: teacher.FakeTeacher(respond)
    inventory.main([])
    write.main([])
    check.main(["train"])
    assemble.main([])
    for stage in ("write", "check", "base", "check2", "complete", "assemble"):
        round2.main([stage, "--target", str(target)])
    for stage in ("inventory", "base", "write", "check", "check2", "complete", "assemble"):
        round3.main([stage, "--target", str(target)])


if __name__ == "__main__":
    main(sys.argv[1])

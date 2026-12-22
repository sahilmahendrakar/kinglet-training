"""The models that write and check the data: one interface, a Bedrock implementation, a fake for tests.

Everything a stage asks a teacher goes through `ask_json`:

  * the call is cached on disk, keyed by a hash of (model, system, messages,
    parameters), so a rerun costs nothing and gives the same answer;
  * every call that really reaches the API is written to the cost ledger, and
    the ledger is checked before the call (BudgetExceeded at the stop line);
  * the reply must be strict JSON that passes the caller's validator; if not,
    the model is asked again (the re-ask is a new, also cached, call) up to
    `reasks` times, then the item fails with TeacherError.

KINGLET_DATAGEN_PRICES (JSON, model id -> [input, output] dollars per million tokens) and
KINGLET_DATAGEN_BUDGET (dollars per round) hold the spending down: no call is made for a model without a
price. To use another provider, write a class with `complete` and pass it to `Client`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Protocol

DEFAULT_BUDGET = 10.0         # dollars per round, unless KINGLET_DATAGEN_BUDGET says otherwise


class TeacherError(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    cached: bool = False


class Teacher(Protocol):
    """A chat model that answers one prompt. Implementations do no caching."""

    def complete(self, model: str, system: str, messages: list[dict], params: dict) -> Reply: ...


# ---------------------------------------------------------------- cost ledger

def prices() -> dict[str, list[float]]:
    """KINGLET_DATAGEN_PRICES: JSON, model id -> [input, output] in dollars per million tokens."""
    return {"fake": [0.0, 0.0], **json.loads(os.environ.get("KINGLET_DATAGEN_PRICES", "{}"))}


def cost_of(model: str, tin: int, tout: int) -> float:
    p = prices().get(model)
    if p is None:
        raise SystemExit(f"no price for {model!r}: set KINGLET_DATAGEN_PRICES='{{\"{model}\": [<input>, <output>]}}' "
                         "(dollars per million tokens), so the budget can hold")
    return tin / 1e6 * p[0] + tout / 1e6 * p[1]


class Ledger:
    """Append-only JSONL of every billed call. Thread-safe."""

    def __init__(self, path: str, stop_at: float):
        self.path = path
        self.stop_at = stop_at
        self._lock = threading.Lock()
        self._total = 0.0
        self._rows: list[dict] = []
        if os.path.exists(path):
            for line in open(path):
                if line.strip():
                    r = json.loads(line)
                    self._rows.append(r)
                    self._total += cost_of(r["model"], r["input_tokens"], r["output_tokens"])
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    def total(self) -> float:
        with self._lock:
            return self._total

    def check(self, upcoming: float = 0.0) -> None:
        """Raise BudgetExceeded if the running total (plus an estimate) passes the stop line."""
        t = self.total()
        if t + upcoming >= self.stop_at:
            raise BudgetExceeded(f"estimated spend {t:.4f} + {upcoming:.4f} reaches the stop line {self.stop_at}")

    def add(self, model: str, tin: int, tout: int, stage: str = "", role: str = "") -> float:
        c = cost_of(model, tin, tout)
        row = {"ts": round(time.time(), 3), "model": model, "stage": stage, "role": role,
               "input_tokens": tin, "output_tokens": tout, "est_usd": round(c, 6)}
        with self._lock:
            self._total += c
            self._rows.append(row)
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")
        return c

    def summary(self) -> dict:
        with self._lock:
            rows = list(self._rows)
        by: dict[str, dict] = {}
        for r in rows:
            b = by.setdefault(r["model"], {"calls": 0, "input_tokens": 0, "output_tokens": 0, "est_usd": 0.0})
            b["calls"] += 1
            b["input_tokens"] += r["input_tokens"]
            b["output_tokens"] += r["output_tokens"]
            b["est_usd"] += cost_of(r["model"], r["input_tokens"], r["output_tokens"])
        for b in by.values():
            b["est_usd"] = round(b["est_usd"], 4)
        return {"by_model": by, "est_usd_total": round(sum(b["est_usd"] for b in by.values()), 4),
                "prices_per_million": {m: prices()[m] for m in by}}


# ---------------------------------------------------------------- disk cache

def cache_key(model: str, system: str, messages: list[dict], params: dict) -> str:
    blob = json.dumps({"model": model, "system": system, "messages": messages, "params": params},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class DiskCache:
    def __init__(self, root: str):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def _p(self, key: str) -> str:
        return os.path.join(self.root, key[:2], key + ".json")

    def get(self, key: str) -> dict | None:
        p = self._p(key)
        if os.path.exists(p):
            with open(p) as f:
                return json.load(f)
        return None

    def put(self, key: str, value: dict) -> None:
        p = self._p(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + f".tmp{os.getpid()}.{threading.get_ident()}"
        with open(tmp, "w") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(tmp, p)


# ---------------------------------------------------------------- implementations

RETRYABLE = ("ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException",
             "InternalServerException", "ModelNotReadyException", "TooManyRequestsException",
             "ReadTimeoutError", "ConnectTimeoutError", "EndpointConnectionError")


class BedrockTeacher:
    """Amazon Bedrock Converse API. Credentials come from the environment (never logged)."""

    def __init__(self, region: str | None = None, max_tries: int = 7, base_delay: float = 2.0):
        import boto3
        from botocore.config import Config
        self.client = boto3.client("bedrock-runtime", region_name=region,
                                   config=Config(read_timeout=600, retries={"max_attempts": 1}))
        self.max_tries = max_tries
        self.base_delay = base_delay

    def complete(self, model: str, system: str, messages: list[dict], params: dict) -> Reply:
        kw: dict[str, Any] = {
            "modelId": model,
            "messages": [{"role": m["role"], "content": [{"text": m["content"]}]} for m in messages],
            "inferenceConfig": {k: v for k, v in (("maxTokens", params.get("max_tokens", 4000)),
                                                  ("temperature", params.get("temperature")),
                                                  ("topP", params.get("top_p"))) if v is not None},
        }
        if system:
            kw["system"] = [{"text": system}]
        if params.get("extra"):
            kw["additionalModelRequestFields"] = params["extra"]
        for attempt in range(self.max_tries):
            try:
                r = self.client.converse(**kw)
                break
            except Exception as e:  # noqa: BLE001 - classify by name, never print credentials
                name = type(e).__name__
                code = getattr(e, "response", {}).get("Error", {}).get("Code", "") if hasattr(e, "response") else ""
                if (name in RETRYABLE or code in RETRYABLE) and attempt < self.max_tries - 1:
                    d = self.base_delay * (2 ** attempt) * (0.5 + random.random())
                    time.sleep(d)
                    continue
                raise TeacherError(f"{model}: {code or name}: {str(e)[:300]}") from None
        text = "".join(b.get("text", "") for b in r["output"]["message"]["content"] if "text" in b)
        u = r.get("usage", {})
        # some models report the cached part of a prompt apart from inputTokens: counted as ordinary input
        tin = int(u.get("inputTokens", 0)) + int(u.get("cacheReadInputTokens", 0) or 0) \
            + int(u.get("cacheWriteInputTokens", 0) or 0)
        return Reply(text=text, input_tokens=tin, output_tokens=int(u.get("outputTokens", 0)), model=model)


class FakeTeacher:
    """Deterministic teacher for tests: a pure function of (model, system, messages, params) -> text.
    A re-ask carries the earlier reply in `messages`, so a responder can answer it differently."""

    def __init__(self, responder: Callable[[str, str, list[dict], dict], str]):
        self.responder = responder
        self.calls = 0

    def complete(self, model: str, system: str, messages: list[dict], params: dict) -> Reply:
        self.calls += 1
        out = self.responder(model, system, messages, params)
        tin = sum(len(m["content"].split()) for m in messages) + len(system.split())
        return Reply(text=out, input_tokens=tin, output_tokens=len(out.split()), model=model)


# ---------------------------------------------------------------- strict JSON

def parse_json(text: str) -> Any:
    """Strict JSON: the whole reply (optionally inside one ``` fence) must parse."""
    t = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, flags=re.S)
    if m:
        t = m.group(1)
    return json.loads(t)


@dataclass
class Client:
    """Cached, budgeted, validated access to a teacher."""
    teacher: Teacher
    cache: DiskCache
    ledger: Ledger
    max_workers: int = 6
    reasks: int = 2
    stats: dict = field(default_factory=lambda: {"calls": 0, "cache_hits": 0, "reasks": 0, "failures": 0})

    def __post_init__(self):
        self._lock = threading.Lock()
        self.reask_log: list[dict] = []

    def _bump(self, k: str, n: int = 1) -> None:
        with self._lock:
            self.stats[k] = self.stats.get(k, 0) + n

    def complete(self, model: str, system: str, messages: list[dict], params: dict,
                 stage: str = "", role: str = "") -> Reply:
        key = cache_key(model, system, messages, params)
        hit = self.cache.get(key)
        if hit is not None:
            self._bump("cache_hits")
            return Reply(text=hit["text"], input_tokens=hit["input_tokens"],
                         output_tokens=hit["output_tokens"], model=model, cached=True)
        cost_of(model, 0, 0)                 # refuses a model without a price before anything is spent
        self.ledger.check()
        r = self.teacher.complete(model, system, messages, params)
        self._bump("calls")
        self.ledger.add(model, r.input_tokens, r.output_tokens, stage=stage, role=role)
        self.cache.put(key, {"text": r.text, "input_tokens": r.input_tokens,
                             "output_tokens": r.output_tokens, "model": model})
        return r

    def ask_json(self, model: str, system: str, prompt: str, params: dict,
                 validate: Callable[[Any], list[str]] | None = None,
                 stage: str = "", role: str = "") -> Any:
        """Ask, parse strictly, validate; re-ask with the problems on failure."""
        messages = [{"role": "user", "content": prompt}]
        last = ""
        for attempt in range(self.reasks + 1):
            r = self.complete(model, system, messages, params, stage=stage, role=role)
            try:
                obj = parse_json(r.text)
                errs = validate(obj) if validate else []
            except (json.JSONDecodeError, ValueError) as e:
                obj, errs = None, [f"not valid JSON: {e}"]
            if not errs:
                return obj
            last = "; ".join(errs[:8])
            with self._lock:
                self.reask_log.append({"stage": stage, "attempt": attempt, "errors": last[:300]})
            if attempt < self.reasks:
                self._bump("reasks")
                messages = messages + [
                    {"role": "assistant", "content": r.text[:6000]},
                    {"role": "user", "content": "Your reply could not be used: " + last
                     + "\nReply again with the complete corrected JSON only, no other text."},
                ]
        self._bump("failures")
        raise TeacherError(f"invalid output after {self.reasks} re-asks: {last}")

    def map(self, fn: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
        """Run fn over items with bounded concurrency. Exceptions are returned, not raised,
        except BudgetExceeded, which stops the batch."""
        items = list(items)
        self.ledger.check()

        def safe(x):
            try:
                return fn(x)
            except BudgetExceeded:
                raise
            except Exception as e:  # noqa: BLE001
                return e
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            return list(ex.map(safe, items))


def make_client(root: str, ledger_path: str, max_workers: int = 6, stop_at: float | None = None,
                teacher: Teacher | None = None) -> Client:
    stop_at = float(os.environ.get("KINGLET_DATAGEN_BUDGET", DEFAULT_BUDGET)) if stop_at is None else stop_at
    return Client(teacher=teacher or BedrockTeacher(), cache=DiskCache(root), ledger=Ledger(ledger_path, stop_at),
                  max_workers=max_workers)

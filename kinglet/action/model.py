"""The action decision model: LoRA adapters trained on a d1 decision model's own scoring path.

What is trained: LoRA adapters (peft) on the language trunk of a Liquid d1 model. Nothing else
changes: the prompt is the one the untrained model gets (`kinglet.models._d1.D1Picker`:
`option_lists` + `question`, rendered by the checkpoint's own prompt code) and the score per
option is the one its `system_one_batch` returns (the model's own readout and temperature),
only computed with gradients. So an adapter drops into the existing evaluation path:

    python -m kinglet.evaluate --models d1-2b@runs/action --prefilter bienc@runs/gate:32 --query heard

Backends (one per checkpoint family; each returns, per request, a tensor of option logits
whose softmax IS the model's probability vector):

  lfm3   d1-2B (LFM3-VL). The model's engine (`model.engine`, runner.SystemOne) builds the
         token sequences (`_sequences`), pads them (`_rows`) and reads the answer slot
         (`_slot_logits`: backbone, then the LM head on the slot only, log-softmax over the
         vocabulary); each option scores its best code form (`prompt.readout_table`),
         divided by the release's calibration temperature, exactly as `prompt.readouts`.
  omni   d1-omni-600M (bidirectional LFM2.5 encoder + decision head). `prompt.encode`
         builds ids and marker positions; trunk and head run as in `D1OmniModel._forward`;
         logits at the option markers divided by the per-size temperature from config.json.
  tiny   a randomly initialised stand-in (`TinyD1`, ~100k parameters, toy tokenizer) for the
         unit tests: no download, same API (`system_one_batch`), same LoRA module names.

`consistency(...)` compares the backend's softmax with the model's own `system_one_batch`
on real requests; the trainer runs it before the first step and refuses to train on a
mismatch, so a silent drift between the training readout and the evaluated one cannot happen.

LoRA targets (the nn.Linear modules of each model's language trunk):
  d1-2B         model.language_model.layers.N.{self_attn.{q,k,v,o,gate}_proj, conv.{in,out}_proj,
                feed_forward.w{1,2,3}}; the vision tower, projector and the tied LM head stay frozen.
  d1-omni-600M  encoder.layers.N.{self_attn.{q,k,v,out}_proj, conv.{in,out}_proj, feed_forward.w{1,2,3}}
                and the decision head's feed-forward and scorer linears (head.head.layers.N.linear{1,2},
                head.scorer.{1,3}); not the head's nn.MultiheadAttention (it reads its weights
                directly, LoRA cannot wrap it), not the vision / audio encoders.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import math
import os
import sys
from dataclasses import dataclass

import torch
from torch import nn

from ..schema import Moment, NOT_YET
from ..models._d1 import D1Picker
from ..models.base import instruction_text

ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_CONFIG = "adapter_config.json"
POSTTRAIN_INFO = "posttrain.json"

_LAYER = r"\.layers\.\d+\."
LFM3_TARGETS = (r"model\.language_model" + _LAYER +
                r"(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|conv\.(in_proj|out_proj)|feed_forward\.(w1|w2|w3))")
OMNI_TARGETS = (r"(encoder" + _LAYER +
                r"(self_attn\.(q_proj|k_proj|v_proj|out_proj)|conv\.(in_proj|out_proj)|feed_forward\.(w1|w2|w3))"
                r"|head\.head" + _LAYER + r"(linear1|linear2)|head\.scorer\.(1|3))")
TINY_TARGETS = r"layers\.\d+\." + r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|feed_forward\.(w1|w2|w3))"


@dataclass(frozen=True)
class Base:
    picker: str          # "module:Class" of the untrained adapter (kinglet.models)
    backend: str         # lfm3 | omni | tiny
    targets: str         # peft target_modules regex (full match on module names)
    train_dtype: str     # dtype of the frozen base weights during training on a GPU
    amp: str             # bf16 autocast on cuda, or off


BASES = {
    "d1-2b": Base("kinglet.models.d1_2b:D1TwoBPicker", "lfm3", LFM3_TARGETS, "bfloat16", "bf16"),
    # d1-omni's model card warns against bfloat16: it trains in float32 (no autocast) and is
    # evaluated in the untrained model's dtype (float16 on a GPU, float32 on CPU)
    "d1-omni-600m": Base("kinglet.models.d1_omni:D1OmniPicker", "omni", OMNI_TARGETS, "float32", "off"),
    "d1-tiny": Base("kinglet.action.model:TinyD1Picker", "tiny", TINY_TARGETS, "float32", "off"),   # tests only
}


def get_base(name: str) -> Base:
    if name not in BASES:
        raise ValueError(f"unknown post-training base {name!r}; use one of {sorted(BASES)}")
    return BASES[name]


def make_base_picker(name: str, device: str = "cpu") -> D1Picker:
    mod, cls = get_base(name).picker.split(":")
    return getattr(importlib.import_module(mod), cls)(device=device)


# ---------------------------------------------------------------- examples

NOT_YET_MODES = ("mask", "negative", "train")


@dataclass
class Example:
    """One training / dev item: the moment as shown (shortlisted, candidates in shown order)
    and everything the loss needs, aligned with the model's options (distinct texts)."""
    moment: Moment
    state: str
    question: dict
    option_ids: list[list[str]]   # per model option: the option ids that share its text
    gold: list[bool]              # per model option: an acceptable answer (@not_yet only with not_yet="train")
    in_loss: list[bool]           # per model option: part of the softmax the loss uses

    @property
    def request(self) -> tuple[str, dict]:
        return self.state, self.question


def build_example(picker: D1Picker, moment: Moment, not_yet: str = "train") -> Example:
    """The untrained adapter's prompt for this moment, with gold and loss masks.

    not_yet = "train": @not_yet is in the softmax and is an acceptable answer wherever the
    moment's gold holds it, so the model learns to wait. Kinglet is trained this way.
    not_yet = "mask": @not_yet is shown (the prompt is the inference prompt) but left out
    of the loss, so waiting is not trained here.
    not_yet = "negative": @not_yet is in the softmax as a wrong answer.
    """
    if not_yet not in NOT_YET_MODES:
        raise ValueError(f"not_yet must be one of {NOT_YET_MODES}, got {not_yet!r}")
    opts, cand, fixed = picker.option_lists(moment)
    texts = cand + fixed
    by_text: dict[str, list[str]] = {t: [] for t in texts}
    for oid, t in opts:
        by_text[t].append(oid)
    gold_set = set(moment.gold_ids) - ({NOT_YET} if not_yet != "train" else set())
    ids = [by_text[t] for t in texts]
    gold = [any(o in gold_set for o in g) for g in ids]
    in_loss = [not (not_yet == "mask" and NOT_YET in g) for g in ids]
    return Example(moment, instruction_text(moment), picker.question(texts), ids, gold, in_loss)


def shown_order(moment: Moment, order: list[str]) -> Moment:
    """The moment with its candidates in this order (ids of moment.context.candidates)."""
    by = moment.context.by_id()
    if sorted(order) != sorted(by):
        raise ValueError(f"{moment.id}: order does not list the moment's candidates")
    ctx = dataclasses.replace(moment.context, candidates=[by[i] for i in order])
    return dataclasses.replace(moment, context=ctx)


def example_loss(logits: torch.Tensor, ex: Example) -> torch.Tensor:
    """Multi-positive softmax NLL over the options in the loss: -log sum_{gold} p."""
    dev = logits.device
    keep = torch.tensor(ex.in_loss, device=dev)
    gold = torch.tensor(ex.gold, device=dev) & keep
    if not bool(gold.any()):
        raise ValueError(f"{ex.moment.id}: no acceptable option among the options in the loss")
    z = logits.float()
    neg = torch.finfo(z.dtype).min
    return torch.logsumexp(z.masked_fill(~keep, neg), 0) - torch.logsumexp(z.masked_fill(~gold, neg), 0)


# ---------------------------------------------------------------- backends

def _omni_logits(model, requests):
    """D1OmniModel._forward with gradients: (logits per request, tokens per request)."""
    mod = sys.modules[type(model).__module__]
    tok, device = model.tokenizer, model.device
    rows = []
    for state, qd in requests:
        q = mod.as_question(qd)
        ids, markers = mod.encode(tok, "" if state is None else state, q, model.config.max_length, None, False)
        rows.append((ids, markers, q))
    seqs = [model.encoder.embed_tokens(torch.tensor(ids, device=device)) for ids, _, _ in rows]
    lengths = torch.tensor([len(ids) for ids, _, _ in rows], device=device)
    h = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
    pad = torch.arange(h.shape[1], device=device)[None] < lengths[:, None]
    h = model.encoder(h, pad, torch.zeros(len(rows), dtype=torch.long, device=device))
    k = max(len(m) for _, m, _ in rows)
    marker_pos = torch.zeros(len(rows), k, dtype=torch.long, device=device)
    marker_mask = torch.zeros(len(rows), k, dtype=torch.bool, device=device)
    for i, (_, m, _) in enumerate(rows):
        marker_pos[i, :len(m)] = torch.tensor(m, device=device)
        marker_mask[i, :len(m)] = True
    qtype = torch.tensor([mod.QTYPES[q.type] for _, _, q in rows], device=device)
    logits = model.head(h, pad, marker_pos, marker_mask, qtype)
    temps = model.config.temperatures
    out = []
    for (_, _, q), z in zip(rows, logits):
        t = temps.get(mod.temperature_key(q), temps.get(q.type, 1.0))
        out.append(z[:q.options] / t)
    return out, [len(ids) for ids, _, _ in rows]


def _lfm3_logits(model, requests):
    """runner.SystemOne._padded with gradients, one choice question per request."""
    eng = model.engine
    runner = sys.modules[type(eng).__module__]
    prompt = sys.modules[runner.readouts.__module__]
    reqs = [(state, [eng.ask(qd)], []) for state, qd in requests]
    seqs = eng._sequences(reqs)
    if len(seqs) != len(reqs):
        raise RuntimeError(f"expected one sequence per request, got {len(seqs)} for {len(reqs)}")
    slots = []
    for r, s in enumerate(seqs):
        q = reqs[s[0]][1][0]
        qslots = prompt.question_slots(q, eng.tokenizer)
        if len(qslots) != 1 or len(s[5]) != 1 or len(s[5][0]) != 1:
            raise RuntimeError("a choice question is read at one answer slot")
        slots.append((r, (s[0], 0), qslots[0], s[5][0][0]))
    logz, _ = eng._slot_logits(seqs, list(range(len(seqs))), slots, None)
    out = []
    for j, (_, _, q, _) in enumerate(slots):
        tokens, forms, _ = prompt.readout_table(eng.tokenizer, q)
        vals = logz[j, torch.tensor(tokens, device=logz.device)]
        scores = vals[torch.from_numpy(forms).to(logz.device)].max(-1).values
        t = eng.calibration.temperature(q) if eng.calibration is not None else 1.0
        out.append(scores / t)
    return out, [len(s[2]) for s in seqs]


def _tiny_logits(model, requests):
    return model.option_logits(requests)


BACKENDS = {"lfm3": _lfm3_logits, "omni": _omni_logits, "tiny": _tiny_logits}


# ---------------------------------------------------------------- LoRA

def lora_config(r: int, alpha: float, dropout: float, targets: str):
    from peft import LoraConfig
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=targets, bias="none")


def inject_lora(model: nn.Module, cfg) -> list[str]:
    """Add LoRA adapters in place; freeze everything else. Returns the wrapped module names."""
    from peft import inject_adapter_in_model
    from peft.tuners.lora import LoraLayer
    inject_adapter_in_model(cfg, model, adapter_name="default")
    names = [n for n, m in model.named_modules() if isinstance(m, LoraLayer)]
    if not names:
        raise ValueError(f"LoRA target_modules {cfg.target_modules!r} matched no module")
    for n, p in model.named_parameters():
        p.requires_grad = "lora_" in n
    return names


def save_adapter(model: nn.Module, folder: str, lcfg: dict, info: dict) -> None:
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    sd = {k: v.detach().to("cpu").contiguous() for k, v in get_peft_model_state_dict(model).items()}
    save_file(sd, os.path.join(folder, ADAPTER_WEIGHTS))
    with open(os.path.join(folder, ADAPTER_CONFIG), "w") as f:
        json.dump(lcfg, f, indent=1)
    with open(os.path.join(folder, POSTTRAIN_INFO), "w") as f:
        json.dump(info, f, indent=1)


def adapter_dir(path: str) -> str:
    """An adapter folder, or a run folder (-> its best/)."""
    if os.path.exists(os.path.join(path, ADAPTER_WEIGHTS)):
        return path
    best = os.path.join(path, "best")
    if os.path.exists(os.path.join(best, ADAPTER_WEIGHTS)):
        return best
    raise FileNotFoundError(f"no adapter at {path!r} (expected {ADAPTER_WEIGHTS} there or in {best!r})")


def load_adapter(model: nn.Module, folder: str) -> dict:
    """Inject the saved LoRA config into a freshly loaded base and load its weights. Strict:
    every saved tensor must land on a LoRA parameter and every LoRA parameter must be loaded."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    with open(os.path.join(folder, ADAPTER_CONFIG)) as f:
        lc = json.load(f)
    inject_lora(model, lora_config(lc["r"], lc["alpha"], lc["dropout"], lc["target_modules"]))
    sd = load_file(os.path.join(folder, ADAPTER_WEIGHTS))
    res = set_peft_model_state_dict(model, sd)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        raise ValueError(f"{folder}: {len(unexpected)} adapter tensors match no module, e.g. {unexpected[:3]}")
    n_lora = sum(1 for n, _ in model.named_parameters() if "lora_" in n)
    if n_lora != len(sd):
        raise ValueError(f"{folder}: {len(sd)} adapter tensors for {n_lora} LoRA parameters")
    with open(os.path.join(folder, POSTTRAIN_INFO)) as f:
        return json.load(f)


# ---------------------------------------------------------------- the trainable model

class PostTrainModel:
    """A d1 base with LoRA, scored with gradients through its own readout."""

    def __init__(self, base: str, device: str = "cpu", train_dtype: str | None = None):
        self.base_name, self.base = base, get_base(base)
        self.picker = make_base_picker(base, device)
        if train_dtype:
            self.picker.load_dtype = train_dtype

    def load(self) -> None:
        """Load the base WITHOUT transformers' hub kernels (USE_HUB_KERNELS=NO during the load only).

        transformers (5.x, with the `kernels` package) kernelizes a model at load in INFERENCE mode
        and re-kernelizes it in TRAINING mode on every `.train()`. On CUDA the TRAINING-mode mapping
        for d1-2B fails (a signature mismatch in the mamba-ssm `causal_conv1d_fn` kernel), and
        inference-only kernels need not have a backward. Training therefore
        runs the model's plain torch paths; the consistency check compares those with the same
        model's own `system_one_batch`. Evaluation (kinglet.evaluate, a separate process) loads the
        base and the adapter with the default kernels, exactly as the untrained model."""
        old = os.environ.get("USE_HUB_KERNELS")
        os.environ["USE_HUB_KERNELS"] = "NO"
        try:
            self.picker.load()
        finally:
            if old is None:
                os.environ.pop("USE_HUB_KERNELS", None)
            else:
                os.environ["USE_HUB_KERNELS"] = old
        self.model = self.picker.model
        self.hub_kernels = bool(getattr(self.model, "use_kernels", False))

    @property
    def device(self) -> str:
        return self.picker.device

    def add_lora(self, r: int, alpha: float, dropout: float, targets: str = "") -> dict:
        lc = {"r": r, "alpha": alpha, "dropout": dropout, "target_modules": targets or self.base.targets}
        self.lora_modules = inject_lora(self.model, lora_config(**{"r": r, "alpha": alpha, "dropout": dropout,
                                                                   "targets": lc["target_modules"]}))
        self.model.to(self.device)          # new adapter weights onto the model's device
        self.lora = lc
        return lc

    def trainable(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def param_counts(self) -> dict:
        n_all = sum(p.numel() for p in self.model.parameters())
        n_tr = sum(p.numel() for p in self.trainable())
        return {"total": n_all, "trainable": n_tr, "lora_modules": len(getattr(self, "lora_modules", []))}

    def logits(self, examples: list[Example]) -> tuple[list[torch.Tensor], list[int]]:
        out, toks = BACKENDS[self.base.backend](self.model, [e.request for e in examples])
        for e, z in zip(examples, out):
            if z.shape[0] != len(e.option_ids):
                raise RuntimeError(f"{e.moment.id}: {z.shape[0]} scores for {len(e.option_ids)} options")
        return out, toks

    def thought_loss(self, pairs: list[tuple[str, str]]) -> torch.Tensor:
        """Mean per-token NLL of each target thought after its prompt, the model read left to right (its plain
        causal forward, LoRA included): the model learns to write the teacher's one-line reason."""
        tok = getattr(getattr(self.model, "engine", None), "tokenizer", None) or self.picker.tokenizer
        rows = []
        for prompt, target in pairs:
            p = tok.encode(prompt, add_special_tokens=False)[-1024:]
            t = tok.encode(" " + target + "\n", add_special_tokens=False)[:48]
            rows.append((p + t, [-100] * len(p) + t))
        width = max(len(i) for i, _ in rows)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids = torch.tensor([i + [pad] * (width - len(i)) for i, _ in rows], device=self.device)
        lab = torch.tensor([l + [-100] * (width - len(l)) for _, l in rows], device=self.device)
        mask = (lab != -100) | (torch.arange(width, device=self.device)[None, :] <
                                torch.tensor([len(i) for i, _ in rows], device=self.device)[:, None])
        out = self.model(input_ids=ids, attention_mask=mask.long())
        first = min(l.index(next(x for x in l if x != -100)) for _, l in rows) - 1   # only the written part's logits
        logits = out.logits[:, first:-1].float()
        tgt = lab[:, first + 1:]
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                ignore_index=-100, reduction="none").view(tgt.shape)
        per = nll.sum(1) / (tgt != -100).sum(1).clamp(min=1)
        return per.mean()

    def save(self, folder: str, info: dict) -> None:
        save_adapter(self.model, folder, self.lora, {"base": self.base_name, **info})

    def consistency(self, examples: list[Example]) -> float:
        """Largest |p_backend - p_model| over the options of these examples (no grad)."""
        was = self.model.training
        self.model.eval()
        with torch.no_grad():
            mine, _ = self.logits(examples)
            theirs = self.model.system_one_batch([(e.state, {"pick": e.question}) for e in examples])
        worst = 0.0
        for z, out in zip(mine, theirs):
            p_model = list(out["answers"]["pick"]["probabilities"].values())
            p_mine = torch.softmax(z.float(), 0).tolist()
            worst = max(worst, max(abs(a - b) for a, b in zip(p_mine, p_model)))
        self.model.train(was)
        return worst


# ---------------------------------------------------------------- evaluation (kinglet.models)

def label(base: str, path: str) -> str:
    d = os.path.normpath(path)
    b = os.path.basename(d)
    if b in ("best", "last"):
        return f"{base}-{os.path.basename(os.path.dirname(d))}" + ("" if b == "best" else "-last")
    return f"{base}-{b}"


def load_posttrained_picker(base: str, path: str, device: str = "cpu") -> D1Picker:
    """The untrained picker for `base`, with the LoRA adapter at `path` added after its load():
    the same prompt, the same scoring code, the same dtype as the untrained run."""
    folder = adapter_dir(path)
    with open(os.path.join(folder, POSTTRAIN_INFO)) as f:
        info = json.load(f)
    if info.get("base") != base:
        raise ValueError(f"{path} holds an adapter for {info.get('base')!r}, not {base!r}")
    q = os.environ.get("KINGLET_QUERY", "full") or "full"
    if q != info.get("query"):
        raise ValueError(f"{base}@{path}: trained with --query {info.get('query')}; run evaluate with "
                         f"--query {info.get('query')} (KINGLET_QUERY is {q!r})")
    picker = make_base_picker(base, device)
    picker.name = label(base, path)
    base_load, base_info = picker.load, picker.info

    def load():
        base_load()
        load_adapter(picker.model, folder)
        picker.model.to(picker.device).eval()

    def info_():
        d = base_info()
        d.update({"adapter": folder, "adapter_step": info.get("step"), "selected_by": info.get("selected_by"),
                  "trained_k": info.get("k"), "trained_shortlist": info.get("shortlist")})
        return d
    picker.load, picker.info = load, info_
    return picker


# ---------------------------------------------------------------- tiny stand-in (tests)

class TinyTokenizer:
    """Words hashed into a small vocabulary; ids 0-4 are pad, bos, question, option, mask."""
    PAD, BOS, Q, OPT, MASK = range(5)

    def __init__(self, vocab: int = 512):
        self.vocab = vocab

    def __call__(self, text: str) -> list[int]:
        return [5 + int(hashlib.md5(w.encode()).hexdigest(), 16) % (self.vocab - 5) for w in text.lower().split()]


class _TinyAttn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d, bias=False) for _ in range(4))

    def forward(self, x, pad):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        a = (q @ k.transpose(1, 2)) / math.sqrt(x.shape[-1])
        a = a.masked_fill(~pad[:, None, :], -1e9).softmax(-1)
        return self.o_proj(a @ v)


class _TinyMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), \
            nn.Linear(2 * d, d, bias=False)

    def forward(self, x):
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class _TinyLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn, self.feed_forward = _TinyAttn(d), _TinyMLP(d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)


class TinyD1(nn.Module):
    """A randomly initialised listwise scorer with the System One choice API (tests only).

    Sequence: bos, state words, question mark, question words, then per option: option
    mark, mask, the option's words (at most 8); every option is scored at its mask, as d1-omni."""

    def __init__(self, vocab: int = 512, d: int = 32, layers: int = 2, temperature: float = 1.3):
        super().__init__()
        self.tok = TinyTokenizer(vocab)
        self.embed_tokens = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(1024, d)
        self.layers = nn.ModuleList(_TinyLayer(d) for _ in range(layers))
        self.scorer = nn.Linear(d, 1)
        self.temperature = temperature

    @property
    def device(self):
        return self.embed_tokens.weight.device

    def encode(self, state: str, q: dict) -> tuple[list[int], list[int]]:
        t = self.tok
        ids = [t.BOS] + t(state or "") + [t.Q] + t(q["instructions"])
        markers = []
        for name, desc in q["criteria"].items():
            markers.append(len(ids) + 1)
            ids += [t.OPT, t.MASK] + t(desc or name)[:8]
        return ids[:1000], markers

    def option_logits(self, requests):
        rows = [self.encode(s, q) for s, q in requests]
        n = max(len(i) for i, _ in rows)
        dev = self.device
        ids = torch.tensor([i + [0] * (n - len(i)) for i, _ in rows], device=dev)
        pad = torch.arange(n, device=dev)[None] < torch.tensor([len(i) for i, _ in rows], device=dev)[:, None]
        h = self.embed_tokens(ids) + self.pos(torch.arange(n, device=dev))[None]
        for layer in self.layers:
            h = h + layer.self_attn(layer.n1(h), pad)
            h = h + layer.feed_forward(layer.n2(h))
        out = []
        for b, (_, m) in enumerate(rows):
            out.append(self.scorer(h[b, torch.tensor(m, device=dev)]).squeeze(-1).float() / self.temperature)
        return out, [len(i) for i, _ in rows]

    @torch.no_grad()
    def system_one_batch(self, requests):
        named = [(s, qs) for s, qs in requests]
        flat = [(s, q) for s, qs in named for q in qs.values()]
        logits, _ = self.option_logits(flat)
        out, i = [], 0
        for s, qs in named:
            answers = {}
            for name, q in qs.items():
                p = torch.softmax(logits[i], 0).tolist()
                answers[name] = {"type": "choice", "probabilities": dict(zip(q["criteria"], p))}
                i += 1
            out.append({"answers": answers, "usage": {"input_tokens": 0, "output_tokens": 0}})
        return out


class TinyD1Picker(D1Picker):
    """`d1-tiny`: the TinyD1 stand-in behind the real D1Picker prompt and readout (tests only).
    Its weights come from a fixed seed, so a reload reproduces the same base for an adapter."""
    name = "d1-tiny"
    license = "test stand-in"
    context_tokens = 1000
    criteria_style = "name"

    def __init__(self, device: str = "cpu", max_options: int | None = None):
        super().__init__("tiny", device, None, max_options)

    def load(self) -> None:
        g = torch.random.get_rng_state()
        torch.manual_seed(1234)
        self.model = TinyD1().to(self.device).eval()
        torch.random.set_rng_state(g)
        self.dtype = "float32"

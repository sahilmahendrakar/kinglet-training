"""Laya (convaiinnovations/laya, English checkpoint): ModernBERT-large + decision head.

A decision model: it reads the question, ALL options and the state in one sequence and
scores every option at that option's own [MASK] token, then softmaxes over the options.

Input format (the model's own, from `rl_common.build_sequence` in the model repo):

    [CLS] choice question: <question> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] <state> [SEP]

The sequence is built by the reference code shipped in the model repo (`rl_common.py`,
loaded from the pinned revision), not re-implemented here.

Limits that shape this adapter (model card + reference code):
  * 512 tokens in total; the question and all options share `head_max_len` = 192 tokens.
    If the options do not fit, the reference code cuts every option to a few tokens and
    the card reports accuracy collapsing (Banking77, 77 labels: 0.425).
  * So a long candidate list is scored in chunks. Each chunk holds as many candidates as
    fit the 192-token budget untruncated (at most 13) plus the three fixed answers, all
    chunks go through the model as one batch, and `merge_chunks` joins them (see
    _common.py). The vendor's own helper for long lists (`laya.shortlist.predict_tournament`)
    also uses groups of 16 but needs a second forward pass and has no fixed answers.
"""
from __future__ import annotations

import importlib.util
import json
import os

from ..schema import Moment
from .base import Picker, option_texts, instruction_text
from ._common import (QUESTION, N_FIXED, resolve_device, count_params_m,
                      plan_chunks, merge_chunks)

_FILES = ["rl_agent_config.json", "rl_common.py", "model.safetensors", "encoder/*", "tokenizer/*"]
# The `laya` pip runtime (0.5.12) refuses fitted temperatures outside this range; the
# shipped "choice:11+" temperature is 0.1006, which it replaces by 0.5.
_TEMP_MIN, _TEMP_MAX = 0.5, 5.0


class LayaPicker(Picker):
    name = "laya"
    calibrated = True           # softmax over the options (merged across chunks)
    gpu_only = False
    license = "apache-2.0"

    def __init__(self, repo: str = "convaiinnovations/laya", device: str = "cpu",
                 revision: str | None = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5",
                 max_options: int = 16):
        self.repo, self.revision = repo, revision
        self.device = resolve_device(device)
        self.max_options = max_options      # per forward pass, the three fixed answers included

    # ------------------------------------------------------------------ setup
    def load(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        folder = snapshot_download(self.repo, revision=self.revision, allow_patterns=_FILES)
        spec = importlib.util.spec_from_file_location("kinglet_laya_rl_common",
                                                      os.path.join(folder, "rl_common.py"))
        self.rl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.rl)                 # the model's reference code
        with open(os.path.join(folder, "rl_agent_config.json")) as f:
            self.cfg = json.load(f)
        self.tok = AutoTokenizer.from_pretrained(os.path.join(folder, "tokenizer"))
        model = self.rl.build_model(self.cfg, encoder_dir=os.path.join(folder, "encoder"))
        model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")), strict=True)
        self.torch = torch
        self.dev = torch.device(self.device)
        self.model = model.to(self.dev).eval()
        self.model.encoder.config.reference_compile = False
        # As the reference API: mixed precision on CUDA only; full float32 on CPU and MPS.
        self.amp = self.dev.type == "cuda"
        self.amp_dtype = self.rl.amp_dtype(self.cfg.get("amp_dtype", "fp16"))
        if self.amp and torch.cuda.get_device_capability(self.dev)[0] < 8:
            self.amp_dtype = torch.float16
        self.max_len, self.head_max_len = self.cfg["max_len"], self.cfg["head_max_len"]
        q_len = len(self.tok("choice question: " + QUESTION, add_special_tokens=False)["input_ids"])
        # Tokens the options of one chunk may use so that the reference code neither
        # shrinks the options (needs 16 spare) nor cuts the question.
        self.option_budget = self.head_max_len - max(16, q_len)

    # ------------------------------------------------------------------ scoring
    def _plan(self, texts: list[str]) -> list[list[int]]:
        """Chunks of candidate indices; `texts` = unique candidate texts + the fixed answers."""
        ids = self.tok([" " + t.replace(self.tok.mask_token, " ") for t in texts],
                       add_special_tokens=False)["input_ids"]
        cost = [1 + min(48, len(x)) for x in ids]       # marker + text, capped at 48 as the model does
        fixed = sum(cost[-N_FIXED:])
        return plan_chunks(len(texts) - N_FIXED, self.max_options - N_FIXED,
                           lambda c: fixed + sum(cost[i] for i in c) <= self.option_budget)

    def _temperature(self, k: int) -> float:
        qt = self.rl.QTYPES["choice"]
        t = self.cfg.get("temperature_by_options", {}).get(
            self.rl.temp_bucket(qt, k), self.cfg.get("temperature", [1.0, 1.0, 1.0])[qt])
        return min(_TEMP_MAX, max(_TEMP_MIN, float(t)))

    def score(self, moment: Moment) -> dict[str, float]:
        torch = self.torch
        opts = option_texts(moment)
        # Options are keyed by their text in the model's schema, so identical texts are
        # scored once and share the score.
        cand = list(dict.fromkeys(t for _, t in opts[:-N_FIXED]))
        fixed = [t for _, t in opts[-N_FIXED:]]
        chunks = self._plan(cand + fixed)
        state = instruction_text(moment)
        items = []
        for chunk in chunks:
            texts = [cand[i] for i in chunk] + fixed
            q = {"t": "choice", "ins": QUESTION, "crit": {t: None for t in texts}}
            seq, markers = self.rl.build_sequence(self.tok, state, q, self.max_len, self.head_max_len)
            if len(markers) != len(texts):
                raise RuntimeError(f"laya: {len(texts)} options do not fit the {self.max_len}-token "
                                   f"context on {moment.id}")
            items.append({"ids": seq, "markers": markers, "qtype": self.rl.QTYPES["choice"],
                          "target": [0.0] * len(markers), "label": -1, "episode": 0,
                          "ep_step": 0, "ep_len": 1, "src": "api"})
        b = self.rl.collate_items([items], self.tok.pad_token_id)
        args = [b[k].to(self.dev) for k in ("input_ids", "attention_mask", "marker_pos",
                                            "marker_mask", "qtype")]
        with torch.no_grad():
            if self.amp:
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    logits, _ = self.model(*args)
            else:
                logits, _ = self.model(*args)
        # One temperature for every chunk (the bucket of the largest), so chunks stay comparable.
        temp = self._temperature(max(len(c) for c in chunks) + N_FIXED)
        logits = (logits.float() / temp).cpu().tolist()
        probs = merge_chunks(chunks, [row[:len(c) + N_FIXED] for row, c in zip(logits, chunks)])
        by_text = dict(zip(cand + fixed, probs))
        return {oid: by_text[text] for oid, text in opts}

    def info(self) -> dict:
        return {"repo": self.repo, "revision": self.revision,
                "params_m": count_params_m(self.model), "license": self.license,
                "device": self.device, "context_tokens": self.max_len,
                "option_tokens_per_pass": self.head_max_len,
                "max_options_per_pass": self.max_options,
                "scoring": "listwise: logit at each option's [MASK], softmax; chunks merged on the fixed answers"}

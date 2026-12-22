"""An instruct LLM read as a decision model: next-token logits of the answer letters.

This is the untrained starting point of the "Jeff 1.0" recipe (arXiv 2610.17205). Jeff
is an instruct LLM + LoRA + a decision head whose learned part starts at zero, so before
training it IS this readout: the options are labelled A, B, C, ..., the model reads the
prompt once, and the logits of the letter tokens at the first answer position are
softmaxed. Nothing is generated. The Jeff model cards report this same baseline as
"zero-shot letter readout".

Prompt: Jeff's, taken from its serving code (github.com/j-geuter/Jeff v1.1.1,
src/jeff/prompting.py, prompt version "direct-options-v1", itself SemIf's):

    system: Apply the supplied criterion to the supplied evidence. Choose exactly one
            listed option. Respond with only its uppercase letter, with no explanation
            or reasoning.
    user:   {"evidence": <state>, "criterion": <question>,
             "options": [{"letter": "A", "description": <option text>}, ...]}

rendered with the model's own chat template, thinking disabled.

Why letters and not a yes/no per option: "wait", "hand off" and "none of these" only
mean something next to the list, so the model has to see the list. Why letters and not
numbers: letters are one token each, "12" is not.

Limit: 16 options per prompt (letters A-P, Jeff's own cap). Longer lists are split into
chunks of up to 13 candidates + the three fixed answers and merged on the fixed answers
(see _common.merge_chunks). On GPU / MPS the chunks run as one left-padded batch, if
the model gives the same logits batched as alone (checked once at load). On CPU they
run one after another, which is faster there than padding.
"""
from __future__ import annotations

import json

from ..schema import Moment
from .base import Picker, option_texts, instruction_text
from ._common import (QUESTION, N_FIXED, resolve_device, device_type, require_gpu,
                      count_params_m, plan_chunks, merge_chunks)

LETTERS = "ABCDEFGHIJKLMNOP"
SYSTEM = ("Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
          "Respond with only its uppercase letter, with no explanation or reasoning.")


class LetterLLMPicker(Picker):
    name = "llm-letters"
    calibrated = True               # softmax over the option letters (merged across chunks)
    gpu_only = False
    license = ""
    context_tokens = 0              # filled in by subclasses, for the docs

    def __init__(self, repo: str, device: str = "cpu", revision: str | None = None,
                 max_options: int = len(LETTERS)):
        if not N_FIXED < max_options <= len(LETTERS):
            raise ValueError(f"max_options must be {N_FIXED + 1}..{len(LETTERS)}")
        self.repo, self.revision = repo, revision
        self.device = resolve_device(device)
        self.max_options = max_options

    # ------------------------------------------------------------------ setup
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self.gpu_only:
            require_gpu(self.name, self.device)
        kind = device_type(self.device)
        self.dtype = {"cpu": "float32", "cuda": "bfloat16"}.get(kind, "float16")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.repo, revision=self.revision)
        self.tok.padding_side = "left"          # the answer position is the last one
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.repo, revision=self.revision, dtype=getattr(torch, self.dtype)).to(self.device).eval()
        ids = [self.tok.encode(c, add_special_tokens=False) for c in LETTERS]
        if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(LETTERS):
            raise RuntimeError(f"{self.repo}: the letters A-P are not one distinct token each")
        self.letter_ids = torch.tensor([i[0] for i in ids], device=self.device)
        self._self_check()

    def _self_check(self) -> None:
        """Decide once, on two fixed prompts, which shortcuts are safe for this model.

        fast_head: read only the 16 letter rows of the output layer from the last hidden
                   state (what Jeff's head does) instead of the full vocabulary at every
                   position. Used only if it reproduces the model's own logits.
        batched:   run several prompts as one left-padded batch. Used only off-CPU and
                   only if a padded prompt gets the same logits as when it runs alone
                   (not a given for models with recurrent / linear-attention layers).
        """
        tol = 0.02 if self.dtype == "float32" else 0.5
        short = self._prompt('Heard so far: "open notes"', ["Open app: Notes", "Open app: Mail"])
        long = self._prompt('Front app: Finder | Heard so far: "search my mail for the invoice"',
                            ["Open app: Notes", "Action: Search mail [Gmail] <query>", "Open app: Maps",
                             "Menu: File > New Window [Finder] (cmd-N)"])
        self.fast_head, self.batched = False, False
        own = [self._logits([short]), self._logits([long])]         # the model's own logits
        try:
            self.fast_head = True
            fast = [self._logits([short]), self._logits([long])]
            d_head = max(float((f - o).abs().max()) for f, o in zip(fast, own))
        except Exception:                                           # no usable shortcut for this architecture
            fast, d_head = own, float("inf")
        self.fast_head = d_head <= tol
        single = fast if self.fast_head else own
        both = self._logits([short, long])
        d_batch = max(float((both[i] - single[i][0]).abs().max()) for i in range(2))
        # Padding costs more than it saves on CPU, so chunks are batched on GPU / MPS only.
        self.batched = d_batch <= tol and device_type(self.device) != "cpu"
        self.check = {"fast_head": self.fast_head, "batched": self.batched,
                      "batch_matches_single": d_batch <= tol,
                      "head_max_logit_diff": None if d_head == float("inf") else round(d_head, 4),
                      "batch_max_logit_diff": round(d_batch, 4)}

    # ------------------------------------------------------------------ scoring
    def _prompt(self, state: str, texts: list[str]) -> str:
        payload = {"evidence": state, "criterion": QUESTION,
                   "options": [{"letter": LETTERS[i], "description": t} for i, t in enumerate(texts)]}
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False)

    def _logits(self, prompts: list[str]):
        """Letter logits [len(prompts), 16] at the first answer position."""
        torch = self.torch
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            if self.fast_head:
                base = getattr(self.model, "model", self.model)
                h = base(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                         use_cache=False, return_dict=True).last_hidden_state[:, -1]
                head = self.model.get_output_embeddings()
                z = h @ head.weight[self.letter_ids].T
                if getattr(head, "bias", None) is not None:
                    z = z + head.bias[self.letter_ids]
            else:
                z = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                               use_cache=False).logits[:, -1, self.letter_ids]
        return z.float().cpu()

    def score(self, moment: Moment) -> dict[str, float]:
        opts = option_texts(moment)
        cand = [t for _, t in opts[:-N_FIXED]]
        fixed = [t for _, t in opts[-N_FIXED:]]
        chunks = plan_chunks(len(cand), self.max_options - N_FIXED)
        state = instruction_text(moment)
        prompts = [self._prompt(state, [cand[i] for i in c] + fixed) for c in chunks]
        if self.batched or len(prompts) == 1:
            z = self._logits(prompts).tolist()
        else:
            z = [self._logits([p])[0].tolist() for p in prompts]
        probs = merge_chunks(chunks, [row[:len(c) + N_FIXED] for row, c in zip(z, chunks)])
        return {oid: p for (oid, _), p in zip(opts, probs)}

    def info(self) -> dict:
        return {"repo": self.repo, "revision": self.revision,
                "params_m": count_params_m(self.model), "license": self.license,
                "device": self.device, "dtype": self.dtype, "context_tokens": self.context_tokens,
                "max_options_per_pass": self.max_options, "gpu_only": self.gpu_only,
                "self_check": self.check,
                "scoring": "listwise: next-token logits of the letters A-P, softmax; chunks merged on the fixed answers"}

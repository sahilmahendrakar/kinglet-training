"""Shared pieces for the off-the-shelf model adapters (nothing here is trained).

* device handling (evaluate.py builds pickers with no arguments);
* the one fixed question that list-reading models are asked;
* chunking of long option lists, and the merge of the chunks' answers.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Callable, Sequence

from ..schema import SPECIALS

N_FIXED = len(SPECIALS)

# Decision models and instruct LLMs need a question next to the state and the options.
# Rerankers and embedders do not see it. Kept short and neutral on purpose: it does not
# explain the three fixed answers, their own texts (schema.SPECIAL_TEXT) do that.
QUESTION = "Which one of the listed options should be done now, given what the person has said so far?"


def resolve_device(device: str) -> str:
    """The device to load on.

    The environment variable KINGLET_DEVICE (cpu | mps | cuda | cuda:0 ...) replaces the
    default "cpu". A device passed explicitly (anything but "cpu") always wins.
    """
    env = os.environ.get("KINGLET_DEVICE", "").strip()
    return env if (env and device == "cpu") else device


def device_type(device: str) -> str:
    return device.split(":")[0]


def require_gpu(name: str, device: str) -> None:
    """Refuse to load a GPU-only model on CPU, unless KINGLET_ALLOW_CPU=1."""
    if device_type(device) == "cpu" and os.environ.get("KINGLET_ALLOW_CPU") != "1":
        raise RuntimeError(
            f"{name} is marked GPU-only. Run it with "
            f"KINGLET_DEVICE=mps or KINGLET_DEVICE=cuda, or set KINGLET_ALLOW_CPU=1 to force CPU.")


@contextmanager
def lenient_kernelized_func():
    """Let remote model code use `use_kernelized_func` on functions that are not hub kernels.

    transformers >= 5.2x depends on the `kernels` package, and then
    `transformers.integrations.use_kernelized_func` is `kernels.use_kernelized_func`, which
    raises at import time for any function not decorated with `use_kernel_forward_from_hub`.
    LiquidAI/d1-2B's `modeling_lfm3.py` (pinned revision) decorates its attention with
    `@use_kernelized_func(apply_rotary_pos_emb)` on a plain function, so its code cannot even
    be imported with transformers 5.26 + kernels 0.19.1.

    Inside this context the decorator skips such functions: a plain function has no hub
    kernel, so registering it could never change what runs (and nothing here calls
    `kernelize`). Functions that are hub kernels are passed on unchanged.
    """
    try:
        import transformers.integrations as ti
        from transformers.integrations import hub_kernels as hk
    except Exception:                                   # no transformers: nothing to patch
        yield
        return
    orig_ti, orig_hk = ti.__dict__.get("use_kernelized_func"), hk.use_kernelized_func

    def lenient(module_names, *more):
        fns = (list(module_names) if isinstance(module_names, (list, tuple)) else [module_names]) + list(more)
        keep = [f for f in fns if hasattr(f, "kernel_layer_name")]
        if not keep:
            return lambda cls: cls
        return orig_hk(keep)

    ti.use_kernelized_func = hk.use_kernelized_func = lenient
    try:
        yield
    finally:
        hk.use_kernelized_func = orig_hk
        if orig_ti is None:
            ti.__dict__.pop("use_kernelized_func", None)
        else:
            ti.use_kernelized_func = orig_ti


def count_params_m(model) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 1)


# ---------------------------------------------------------------- long option lists

def plan_chunks(n: int, max_candidates: int | None = None,
                fits: Callable[[list[int]], bool] | None = None) -> list[list[int]]:
    """Split candidate indices 0..n-1 into consecutive chunks, as few as possible.

    The three fixed answers are NOT part of a chunk: the caller appends them to every
    chunk, so each forward pass is a complete question ("one of these, wait, hand off or
    none of these"). Every chunk has at most `max_candidates` candidates and satisfies
    `fits(chunk)` (e.g. a token budget). A single candidate that does not fit on its own
    still gets a chunk, and the model's own truncation applies to it.

    Candidates are packed in list order, which gives the fewest chunks. If the same
    number of chunks also works with near-equal sizes, the even split is used instead,
    so no chunk is left with one or two stragglers.
    """
    if n == 0:
        return [[]]
    cap = max_candidates or n
    ok = (lambda c: True) if fits is None else fits
    packed: list[list[int]] = [[]]
    for i in range(n):
        if packed[-1] and (len(packed[-1]) >= cap or not ok(packed[-1] + [i])):
            packed.append([])
        packed[-1].append(i)
    parts = len(packed)
    even = [list(range(i * n // parts, (i + 1) * n // parts)) for i in range(parts)]
    return even if all(len(c) <= cap and ok(c) for c in even) else packed


def _lse(xs: Sequence[float]) -> float:
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def merge_chunks(chunks: list[list[int]], scores: list[Sequence[float]]) -> list[float]:
    """One probability per option (candidates in index order, then the three fixed answers).

    `scores[g]` holds chunk g's log-scores in the order: its candidates, then the three
    fixed answers. Log-scores are logits or log-probabilities; any per-chunk offset
    cancels. With a single chunk the result is exactly that chunk's softmax.

    With several chunks, the fixed answers are the common yardstick, because they appear
    in every chunk:
      * a candidate's weight is its odds against the fixed answers taken together, as
        measured inside its own chunk:   exp(s_c - logsumexp(s_fixed));
      * the fixed answers share a total weight of 1, split by their average share across
        chunks;
      * everything is normalised to sum to 1.
    This is the softmax the model would give over the full list if an option's odds
    against the fixed answers did not depend on which other candidates sit next to it
    (independence of irrelevant alternatives). It needs one batched forward pass, no
    second round. A candidate wins only if it beats the fixed answers in its own chunk
    and by more than any candidate elsewhere does in its chunk.
    """
    n = sum(len(c) for c in chunks)
    log_w = [0.0] * n
    shares = [0.0] * N_FIXED
    for chunk, s in zip(chunks, scores):
        if len(s) != len(chunk) + N_FIXED:
            raise ValueError(f"chunk of {len(chunk)} candidates got {len(s)} scores")
        ref = _lse(s[len(chunk):])
        for i, v in zip(chunk, s):
            log_w[i] = v - ref
        for j, v in enumerate(s[len(chunk):]):
            shares[j] += math.exp(v - ref) / len(chunks)
    log_w += [math.log(max(x, 1e-300)) for x in shares]
    z = _lse(log_w)
    return [math.exp(v - z) for v in log_w]


def log_probs(ps: Sequence[float]) -> list[float]:
    return [math.log(max(p, 1e-300)) for p in ps]

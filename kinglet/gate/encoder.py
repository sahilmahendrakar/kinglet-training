"""The pretrained text encoder, plus a tiny random one for tests.

`tiny-random` builds a 2-layer BERT with a character-level WordPiece vocabulary in code:
no download, deterministic for a given seed, and it has a fast tokenizer with offsets
and special-token masks like the real ones. It exists so tests and CLI smoke runs need
no network; it is never a fallback for a missing model.
"""
from __future__ import annotations

import string

import torch
from torch import nn

TINY = "tiny-random"


def _tiny_tokenizer():
    from tokenizers import Tokenizer, normalizers, pre_tokenizers, processors
    from tokenizers.models import WordPiece
    from transformers import PreTrainedTokenizerFast
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    chars = list(string.ascii_lowercase + string.digits + string.punctuation) + ["⌘", "⇧", "⌥", "⌃", "…", "–", "—"]
    vocab = {t: i for i, t in enumerate(specials + chars + ["##" + c for c in chars])}
    tok = Tokenizer(WordPiece(vocab, unk_token="[UNK]", max_input_chars_per_word=100))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def _tiny_config(tok, tiny: dict):
    from transformers import BertConfig
    return BertConfig(vocab_size=len(tok), hidden_size=tiny["hidden"], num_hidden_layers=tiny["layers"],
                      num_attention_heads=tiny["heads"], intermediate_size=tiny["intermediate"],
                      max_position_embeddings=256, pad_token_id=tok.pad_token_id)


def load_backbone(name: str, revision: str | None, tiny: dict, seed: int):
    """(tokenizer, model)."""
    if name == TINY:
        from transformers import BertModel
        tok = _tiny_tokenizer()
        torch.manual_seed(seed)
        return tok, BertModel(_tiny_config(tok, tiny), add_pooling_layer=False)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    # fp32 weights always; mixed precision comes from autocast in the trainer, not from the weights.
    return tok, AutoModel.from_pretrained(name, revision=revision, dtype=torch.float32)


def model_inputs(model: nn.Module, batch: dict, device) -> dict:
    """Only the inputs this backbone takes (ModernBERT has no token_type_ids)."""
    keys = ("input_ids", "attention_mask", "token_type_ids")
    import inspect
    params = inspect.signature(model.forward).parameters
    return {k: batch[k].to(device) for k in keys if k in batch and k in params}


class TextEncoder(nn.Module):
    """Token states + pooled vector for a list of texts."""

    def __init__(self, enc_cfg: dict, seed: int):
        super().__init__()
        self.cfg = enc_cfg
        self.tokenizer, self.model = load_backbone(enc_cfg["name"], enc_cfg["revision"],
                                                   enc_cfg["tiny"], seed)
        self.hidden = int(self.model.config.hidden_size)
        if enc_cfg["pooling"] not in ("mean", "cls"):
            raise ValueError(f"encoder.pooling must be mean or cls, got {enc_cfg['pooling']!r}")
        if enc_cfg["gradient_checkpointing"]:
            self.model.gradient_checkpointing_enable()
        self.frozen = bool(enc_cfg["freeze"])
        if self.frozen:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.model.eval()        # no dropout in a frozen encoder
        return self

    @property
    def device(self):
        return next(self.model.parameters()).device

    def tokenize(self, texts: list[str], max_len: int) -> dict:
        return self.tokenizer(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """(token states B x L x H, pooled B x H). Pooling follows encoder.pooling."""
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            h = self.model(**model_inputs(self.model, batch, self.device)).last_hidden_state
        mask = batch["attention_mask"].to(h.device).unsqueeze(-1).to(h.dtype)
        if self.cfg["pooling"] == "mean":
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        else:
            pooled = h[:, 0]
        return h, pooled

    def encode_texts(self, texts: list[str], max_len: int, chunk: int = 0):
        """Encode in chunks (0 = all at once). Returns (states, pooled, batch) padded to one length.

        A frozen encoder is a fixed function (eval mode, no grad), so its outputs are cached
        per (text, max_len) for the whole run: training a head on a frozen encoder then costs
        one encoder pass per distinct text.
        """
        batch = self.tokenize(texts, max_len)
        if self.frozen:
            return self._encode_cached(texts, max_len, chunk, batch)
        if not chunk or chunk >= len(texts):
            h, p = self(batch)
            return h, p, batch
        hs, ps = [], []
        for i in range(0, len(texts), chunk):
            sub = {k: v[i:i + chunk] for k, v in batch.items()}
            h, p = self(sub)
            hs.append(h)
            ps.append(p)
        return torch.cat(hs), torch.cat(ps), batch

    def _encode_cached(self, texts, max_len, chunk, batch):
        cache = self.__dict__.setdefault("_frozen_cache", {})
        miss = [t for t in dict.fromkeys(texts) if (t, max_len) not in cache]
        if miss:
            mb = self.tokenize(miss, max_len)
            step = chunk or len(miss)
            for i in range(0, len(miss), step):
                sub = {k: v[i:i + step] for k, v in mb.items()}
                h, p = self(sub)
                lens = sub["attention_mask"].sum(1).tolist()
                for j, t in enumerate(miss[i:i + step]):
                    cache[(t, max_len)] = (h[j, :lens[j]].detach(), p[j].detach())
        L = batch["input_ids"].shape[1]
        h = torch.zeros(len(texts), L, self.hidden, device=self.device)
        p = torch.zeros(len(texts), self.hidden, device=self.device)
        for i, t in enumerate(texts):
            hs, ps = cache[(t, max_len)]
            h[i, :hs.shape[0]] = hs
            p[i] = ps
        return h, p, batch


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

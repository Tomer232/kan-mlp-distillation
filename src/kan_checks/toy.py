"""Tiny GPT-2-shaped model used as the synthetic test bed for the D33 checks.

The module names copy Hugging Face ``GPT2LMHeadModel``
(``transformer.wte``, ``transformer.wpe``, ``transformer.h[i].ln_1``,
``.attn``, ``.ln_2``, ``.mlp.c_fc``, ``.mlp.c_proj``, ``transformer.ln_f``,
``lm_head`` tied to ``wte``). That lets the helpers in this package that walk
``model.transformer.h[i].mlp`` run unchanged on the real GPT-2 later.

It is *not* GPT-2: it uses ``nn.Linear`` instead of ``Conv1D``, has no dropout,
and is randomly initialised. Nothing here downloads weights or data.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class ToyMLP(nn.Module):
    """GPT-2-style MLP: c_fc -> GELU(tanh) -> c_proj. Also the default student."""

    def __init__(self, d_in: int, hidden: int, d_out: int | None = None):
        super().__init__()
        d_out = d_in if d_out is None else d_out
        self.c_fc = nn.Linear(d_in, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.act(self.c_fc(x)))


class ToyAttention(nn.Module):
    """Single-head causal self-attention written with explicit matmuls."""

    def __init__(self, d: int):
        super().__init__()
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.d = d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.c_attn(x).split(self.d, dim=-1)
        t = x.shape[-2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d)
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
        return self.c_proj(torch.matmul(scores.softmax(dim=-1), v))


class ToyBlock(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d)
        self.attn = ToyAttention(d)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp = ToyMLP(d, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class _ToyTransformer(nn.Module):
    def __init__(self, vocab: int, n_pos: int, d: int, hidden: int, n_layer: int):
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(n_pos, d)
        self.h = nn.ModuleList(ToyBlock(d, hidden) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)


class ToyGPT(nn.Module):
    """Causal LM with GPT-2 module names and a tied LM head."""

    def __init__(self, vocab: int = 37, n_pos: int = 32, d: int = 16,
                 hidden: int = 64, n_layer: int = 3):
        super().__init__()
        self.transformer = _ToyTransformer(vocab, n_pos, d, hidden, n_layer)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.transformer.wte.weight  # tied, as in GPT-2
        self.config = dict(vocab=vocab, n_pos=n_pos, d=d, hidden=hidden, n_layer=n_layer)

    def forward(self, input_ids: torch.Tensor, stop_after_block: int | None = None) -> torch.Tensor:
        """Return logits, or the residual stream after ``stop_after_block``.

        ``stop_after_block`` models the protocol's MSE-only step (D21): the
        forward stops after the last replaced block and computes no logits.
        """
        t = input_ids.shape[-1]
        pos = torch.arange(t, device=input_ids.device)
        x = self.transformer.wte(input_ids) + self.transformer.wpe(pos)
        for i, block in enumerate(self.transformer.h):
            x = block(x)
            if stop_after_block is not None and i == stop_after_block:
                return x
        return self.lm_head(self.transformer.ln_f(x))


def make_toy_teacher(seed: int = 0, dtype: torch.dtype = torch.float64, **cfg) -> ToyGPT:
    """A frozen, eval-mode toy teacher (D1: eval mode, all weights frozen)."""
    g = torch.random.fork_rng(devices=[])
    with g:
        torch.manual_seed(seed)
        model = ToyGPT(**cfg)
    model = model.to(dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def make_toy_student(d: int, hidden: int, seed: int, dtype: torch.dtype = torch.float64) -> ToyMLP:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        student = ToyMLP(d, hidden)
    return student.to(dtype)


def bos_windows(batch: int, length: int, vocab: int, seed: int, bos_id: int = 0) -> torch.Tensor:
    """Random token windows whose first token is BOS (D6)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, vocab, (batch, length), generator=g)
    ids[:, 0] = bos_id
    return ids


def positions_ge1_mask(batch: int, length: int, device=None) -> torch.Tensor:
    """D6: position 0 is excluded from MSE, KL and m0/k0."""
    mask = torch.ones(batch, length, dtype=torch.bool, device=device)
    mask[:, 0] = False
    return mask

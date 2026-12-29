"""Independent GPT-2 forward pass in NumPy float64, for numerical cross-checks.

This shares no code with transformers or torch: weights are read straight from the
safetensors file with `safetensors.numpy`, and the forward pass is written from the GPT-2
definition (Radford et al., 2019; OpenAI's released gpt-2 model.py):

    h = wte[ids] + wpe[pos]
    per block:  a = attn(ln_1(h));  h = h + a;  m = mlp(ln_2(h));  h = h + m
    attn: causal multi-head self-attention, scale 1/sqrt(d_head), Conv1D weights (x @ W + b)
    mlp:  c_proj(gelu_tanh(c_fc(x)))
    logits = ln_f(h) @ wte.T

It returns the logits and, per block, the MLP input (ln_2 output) and MLP output (before the
residual addition), which are exactly the D2 activation pair. Use it on short sequences only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_state(path: str | Path) -> dict[str, np.ndarray]:
    """Read model.safetensors (or a directory holding it) as float64 arrays, without prefixes."""
    from safetensors.numpy import load_file

    path = Path(path)
    if path.is_dir():
        path = path / "model.safetensors"
    raw = load_file(str(path))
    state = {}
    for k, v in raw.items():
        key = k[len("transformer."):] if k.startswith("transformer.") else k
        state[key] = v.astype(np.float64)
    return state


def _layer_norm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def forward(state: dict[str, np.ndarray], ids, n_head: int, eps: float = 1e-5) -> dict:
    """ids: 1-D sequence of token ids. Returns logits [T, V] and per-layer MLP pairs."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("reference forward takes one sequence")
    T = len(ids)
    n_layer = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("h."))
    h = state["wte.weight"][ids] + state["wpe.weight"][:T]
    D = h.shape[1]
    dh = D // n_head
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    mlp_in, mlp_out = [], []
    for i in range(n_layer):
        p = f"h.{i}."
        x = _layer_norm(h, state[p + "ln_1.weight"], state[p + "ln_1.bias"], eps)
        qkv = x @ state[p + "attn.c_attn.weight"] + state[p + "attn.c_attn.bias"]
        q, k, v = (qkv[:, j * D:(j + 1) * D].reshape(T, n_head, dh).transpose(1, 0, 2) for j in range(3))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
        scores = np.where(mask, -np.inf, scores)
        scores = scores - scores.max(-1, keepdims=True)
        w = np.exp(scores)
        w = w / w.sum(-1, keepdims=True)
        a = (w @ v).transpose(1, 0, 2).reshape(T, D)
        a = a @ state[p + "attn.c_proj.weight"] + state[p + "attn.c_proj.bias"]
        h = h + a
        x = _layer_norm(h, state[p + "ln_2.weight"], state[p + "ln_2.bias"], eps)
        m = gelu_tanh(x @ state[p + "mlp.c_fc.weight"] + state[p + "mlp.c_fc.bias"])
        m = m @ state[p + "mlp.c_proj.weight"] + state[p + "mlp.c_proj.bias"]
        mlp_in.append(x)
        mlp_out.append(m)
        h = h + m
    h = _layer_norm(h, state["ln_f.weight"], state["ln_f.bias"], eps)
    logits = h @ state["wte.weight"].T
    return {"logits": logits, "mlp_in": mlp_in, "mlp_out": mlp_out}


def shifted_nll(logits: np.ndarray, ids) -> float:
    """Mean next-token NLL in nats over positions 1..T-1 (log-sum-exp in float64)."""
    ids = np.asarray(ids)
    z = logits[:-1]
    m = z.max(-1, keepdims=True)
    lse = (m + np.log(np.exp(z - m).sum(-1, keepdims=True)))[:, 0]
    return float((lse - z[np.arange(len(ids) - 1), ids[1:]]).mean())

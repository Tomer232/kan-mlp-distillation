"""D33 item 5: forward KL(p_t || p_s) at temperature 1, chunked and unchunked.

Three implementations that share no code path:

* :func:`kl_reference_float64` -- explicit ``sum p_t (log p_t - log p_s)`` in
  float64 via ``logsumexp``. The independent reference.
* :func:`kl_unchunked` -- ``F.kl_div(..., log_target=True)`` in fp32 (D1: KL
  and log-softmax in fp32 even under bf16 autocast).
* :func:`kl_chunked_from_hidden` -- the shape the stage-2 trainer needs (D15):
  logits are formed chunk by chunk from final hidden states, optionally under
  activation checkpointing, so the full [tokens x vocab] tensor is never alive.

:func:`check_kl_function` and :func:`check_chunking_invariance` are batteries
meant to be pointed at the *production* KL function later. Their expectations
come from closed forms and calculus, not from the implementation under test.

All KL values are means over unmasked positions (D6, D15: positions >= 1).
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

KLFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _flat(logits: torch.Tensor, mask: torch.Tensor):
    v = logits.shape[-1]
    return logits.reshape(-1, v), mask.reshape(-1)


def kl_reference_float64(teacher_logits, student_logits, mask) -> torch.Tensor:
    """Independent reference. Returns a float64 scalar."""
    t, m = _flat(teacher_logits.detach().double(), mask)
    s, _ = _flat(student_logits.double(), mask)
    log_pt = t - torch.logsumexp(t, dim=-1, keepdim=True)
    log_ps = s - torch.logsumexp(s, dim=-1, keepdim=True)
    per_pos = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
    m = m.to(per_pos.dtype)
    return (per_pos * m).sum() / m.sum()


def kl_unchunked(teacher_logits, student_logits, mask) -> torch.Tensor:
    """Production-style unchunked KL. Teacher is detached here (D15)."""
    t, m = _flat(teacher_logits.detach(), mask)
    s, _ = _flat(student_logits, mask)
    out_dtype = torch.promote_types(s.dtype, torch.float32)
    log_pt = F.log_softmax(t.to(out_dtype), dim=-1)
    log_ps = F.log_softmax(s.to(out_dtype), dim=-1)
    per_pos = F.kl_div(log_ps, log_pt, log_target=True, reduction="none").sum(-1)
    return per_pos[m].sum() / m.sum()


def kl_chunked(teacher_logits, student_logits, mask, chunk_size: int) -> torch.Tensor:
    """Chunk over valid positions; sum per-position KL, divide once by the count."""
    t, m = _flat(teacher_logits.detach(), mask)
    s, _ = _flat(student_logits, mask)
    idx = m.nonzero(as_tuple=True)[0]
    total = s.new_zeros((), dtype=torch.promote_types(s.dtype, torch.float32))
    for start in range(0, idx.numel(), chunk_size):
        sel = idx[start:start + chunk_size]
        log_pt = F.log_softmax(t[sel].to(total.dtype), dim=-1)
        log_ps = F.log_softmax(s[sel].to(total.dtype), dim=-1)
        total = total + F.kl_div(log_ps, log_pt, log_target=True, reduction="sum")
    return total / idx.numel()


def _chunk_kl_sum(h_s, h_t, weight):
    log_ps = F.log_softmax((h_s @ weight.t()).to(torch.promote_types(h_s.dtype, torch.float32)), -1)
    log_pt = F.log_softmax((h_t @ weight.t()).to(log_ps.dtype), -1)
    return F.kl_div(log_ps, log_pt, log_target=True, reduction="sum")


def kl_chunked_from_hidden(student_hidden, teacher_hidden, lm_head_weight, mask,
                           chunk_size: int, use_checkpoint: bool = True) -> torch.Tensor:
    """KL from final hidden states (after ``ln_f``), forming logits per chunk.

    With ``use_checkpoint`` each chunk's logits are recomputed during backward
    rather than stored. D21 requires that recomputation to be added to the FLOP
    count where ``FlopCounterMode`` misses it; this function does not count.
    """
    d = student_hidden.shape[-1]
    hs = student_hidden.reshape(-1, d)
    ht = teacher_hidden.detach().reshape(-1, d)
    w = lm_head_weight.detach()  # frozen, tied embedding
    idx = mask.reshape(-1).nonzero(as_tuple=True)[0]
    total = hs.new_zeros((), dtype=torch.promote_types(hs.dtype, torch.float32))
    for start in range(0, idx.numel(), chunk_size):
        sel = idx[start:start + chunk_size]
        if use_checkpoint and hs.requires_grad:
            part = checkpoint(_chunk_kl_sum, hs[sel], ht[sel], w, use_reentrant=False)
        else:
            part = _chunk_kl_sum(hs[sel], ht[sel], w)
        total = total + part
    return total / idx.numel()


# --------------------------------------------------------------------------
# Check batteries
# --------------------------------------------------------------------------

#: Two-class closed form: p_t = (0.5, 0.5), p_s = (0.9, 0.1) at T = 1.
#: Forward KL = 0.5 ln(0.5/0.9) + 0.5 ln(0.5/0.1) = ln(5/3).
#: Reverse KL would be 0.9 ln 1.8 + 0.1 ln 0.2 ~= 0.3681, so direction errors show.
CLOSED_FORM_FORWARD_KL = math.log(5.0 / 3.0)


def check_kl_function(kl_fn: KLFn, *, dtype=torch.float64, seed: int = 0,
                      vocab: int = 23, rtol: float | None = None,
                      require_internal_detach: bool = True) -> dict:
    """Run the KL battery against ``kl_fn(teacher_logits, student_logits, mask)``.

    Raises ``AssertionError`` naming the failed property. Returns a small report.
    """
    rtol = rtol if rtol is not None else (1e-10 if dtype == torch.float64 else 1e-5)
    report = {}

    # 1. Closed form (direction, temperature 1, natural log).
    t = torch.log(torch.tensor([[[0.5, 0.5]]], dtype=dtype))
    s = torch.log(torch.tensor([[[0.9, 0.1]]], dtype=dtype))
    one = torch.ones(1, 1, dtype=torch.bool)
    got = float(kl_fn(t, s, one))
    assert math.isclose(got, CLOSED_FORM_FORWARD_KL, rel_tol=max(rtol, 1e-6)), \
        f"closed form: got {got}, expected ln(5/3)={CLOSED_FORM_FORWARD_KL}"
    report["closed_form"] = got

    g = torch.Generator().manual_seed(seed)
    b, n = 3, 9
    t = torch.randn(b, n, vocab, generator=g, dtype=dtype) * 3
    s = torch.randn(b, n, vocab, generator=g, dtype=dtype) * 3
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[:, 0] = False
    mask[2, 5:] = False  # unequal valid counts per row

    # 2. Agreement with the float64 reference.
    ref = float(kl_reference_float64(t, s, mask))
    got = float(kl_fn(t, s, mask))
    assert math.isclose(got, ref, rel_tol=rtol), f"reference: got {got}, ref {ref}"
    report["random_vs_reference"] = (got, ref)

    # 3. Zero at equality; invariance to a per-position logit shift.
    zero = float(kl_fn(t, t.clone(), mask))
    assert abs(zero) < 10 * rtol, f"KL(p||p) should be 0, got {zero}"
    shift = torch.randn(b, n, 1, generator=g, dtype=dtype) * 5
    shifted = float(kl_fn(t + shift, s - shift, mask))
    assert math.isclose(shifted, ref, rel_tol=10 * rtol), f"shift invariance: {shifted} vs {ref}"

    # 4. Masked positions are ignored.
    s_noise = s.clone()
    s_noise[~mask] = torch.randn(int((~mask).sum()), vocab, generator=g, dtype=dtype) * 50
    masked = float(kl_fn(t, s_noise, mask))
    assert math.isclose(masked, ref, rel_tol=10 * rtol), "masked positions changed the KL"

    # 5. Gradient wrt student logits = (softmax(s) - softmax(t)) * mask / n_valid.
    s_req = s.clone().requires_grad_(True)
    t_req = t.clone().requires_grad_(True)
    kl_fn(t_req, s_req, mask).backward()
    expected = (s.softmax(-1) - t.softmax(-1)) * mask.unsqueeze(-1) / mask.sum()
    assert torch.allclose(s_req.grad, expected, rtol=100 * rtol, atol=100 * rtol * expected.abs().max()), \
        "gradient wrt student logits differs from softmax(s) - softmax(t)"
    if require_internal_detach:
        assert t_req.grad is None or float(t_req.grad.abs().max()) == 0.0, \
            "gradient reached the teacher logits; D15 requires a detached teacher"
    report["grad_max_err"] = float((s_req.grad - expected).abs().max())
    return report


def check_chunking_invariance(chunked_fn: Callable[..., torch.Tensor], *, dtype=torch.float64,
                              seed: int = 0, chunk_sizes=(1, 4, 7, 1000), vocab: int = 19,
                              rtol: float | None = None) -> dict:
    """Chunked KL must equal the float64 reference in value and in gradient.

    ``chunked_fn(teacher_logits, student_logits, mask, chunk_size)``. Chunk sizes
    include 1, a non-divisor of the token count and one larger than it.
    """
    rtol = rtol if rtol is not None else (1e-10 if dtype == torch.float64 else 1e-5)
    g = torch.Generator().manual_seed(seed)
    b, n = 2, 11
    t = torch.randn(b, n, vocab, generator=g, dtype=dtype) * 2
    s0 = torch.randn(b, n, vocab, generator=g, dtype=dtype) * 2
    mask = torch.ones(b, n, dtype=torch.bool)
    mask[:, 0] = False
    mask[1, 8:] = False

    s_ref = s0.clone().requires_grad_(True)
    ref = kl_reference_float64(t, s_ref, mask)
    ref.backward()
    out = {}
    for cs in chunk_sizes:
        s = s0.clone().requires_grad_(True)
        val = chunked_fn(t, s, mask, cs)
        val.backward()
        assert math.isclose(float(val.detach()), float(ref.detach()), rel_tol=rtol), \
            f"chunk_size={cs}: value {float(val.detach())} vs reference {float(ref.detach())}"
        assert torch.allclose(s.grad.double(), s_ref.grad, rtol=100 * rtol,
                              atol=100 * rtol * float(s_ref.grad.abs().max())), \
            f"chunk_size={cs}: gradient differs from reference"
        out[cs] = float(val.detach())
    return out

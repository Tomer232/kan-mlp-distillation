"""D33 item 9 (and the D21 preconditions): FLOP counting.

* :func:`count_flops` wraps ``torch.utils.flop_counter.FlopCounterMode``.
* :func:`matmul_flops_check` -- D21 precondition: a matmul of known size must
  give 2mnk.
* :func:`mlp_train_step_flops_analytic` -- analytical forward/backward FLOPs of
  a one-hidden-layer MLP student, in the counter's convention (one multiply-add
  = 2 FLOPs; bias adds, activations and the loss are *not* counted by the
  counter). Backward = weight gradients for both layers + input gradient of
  layer 2 + input gradient of layer 1 only when the student input requires grad
  (on the KL path in multi-block cells it does; on the local MSE path it does
  not, D24).
* :func:`toy_forward_flops_analytic` -- matmul FLOPs of the toy GPT forward,
  full or truncated after a block (D21: MSE-only steps compute no logits).
* :func:`a2_updates_for_flop_match` -- D21: A2 stops at the complete update
  nearest to A3's cumulative FLOPs; the residual mismatch is returned.

Not here: the frozen per-primitive cost table for elementwise and basis
operations (D21 says it is frozen before stage 2; this module only checks that
the counter really gives them zero, so the table is needed), recomputation
from checkpointing, and reconciliation against wall time.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch.utils.flop_counter import FlopCounterMode


def count_flops(fn: Callable[[], object]) -> tuple[int, dict[str, int]]:
    with FlopCounterMode(display=False) as fc:
        fn()
    by_op = {str(k): int(v) for k, v in fc.get_flop_counts().get("Global", {}).items()}
    return int(fc.get_total_flops()), by_op


def matmul_flops_check(m: int, n: int, k: int, dtype=torch.float32) -> tuple[int, int]:
    a = torch.randn(m, k, dtype=dtype)
    b = torch.randn(k, n, dtype=dtype)
    counted, _ = count_flops(lambda: a @ b)
    return counted, 2 * m * n * k


def mlp_train_step_flops_analytic(tokens: int, d_in: int, hidden: int, d_out: int | None = None,
                                  input_requires_grad: bool = False) -> dict[str, int]:
    d_out = d_in if d_out is None else d_out
    t = tokens
    fwd = 2 * t * (d_in * hidden + hidden * d_out)
    bwd = 2 * t * (d_in * hidden + hidden * d_out)  # weight gradients
    bwd += 2 * t * hidden * d_out                   # layer-2 input gradient
    if input_requires_grad:
        bwd += 2 * t * d_in * hidden                # layer-1 input gradient
    return {"forward": fwd, "backward": bwd, "total": fwd + bwd}


def toy_forward_flops_analytic(tokens_per_seq: int, batch: int, d: int, hidden: int, vocab: int,
                               n_layer: int, stop_after_block: int | None = None) -> int:
    t, b = tokens_per_seq, batch
    n_blocks = n_layer if stop_after_block is None else stop_after_block + 1
    per_block = (2 * b * t * d * 3 * d        # c_attn
                 + 2 * b * t * t * d          # q k^T
                 + 2 * b * t * t * d          # attn @ v
                 + 2 * b * t * d * d          # attn c_proj
                 + 2 * b * t * d * hidden     # mlp c_fc
                 + 2 * b * t * hidden * d)    # mlp c_proj
    total = n_blocks * per_block
    if stop_after_block is None:
        total += 2 * b * t * d * vocab        # lm_head
    return total


def a2_updates_for_flop_match(a3_total_flops: int, a1_flops_per_update: int,
                              min_updates: int = 0) -> tuple[int, int, float]:
    """Nearest complete number of MSE-only updates to A3's total FLOPs.

    Returns (updates, achieved FLOPs, signed relative residual). This fixture
    takes the smaller count on an exact tie. D21 leaves that choice open.
    ``min_updates`` is N, since A2 continues A1 (D20).
    """
    if a1_flops_per_update <= 0:
        raise ValueError("per-update FLOPs must be positive")
    lo = a3_total_flops // a1_flops_per_update
    best = min((lo, lo + 1), key=lambda u: (abs(u * a1_flops_per_update - a3_total_flops), u))
    best = max(best, min_updates)
    achieved = best * a1_flops_per_update
    return best, achieved, (achieved - a3_total_flops) / a3_total_flops

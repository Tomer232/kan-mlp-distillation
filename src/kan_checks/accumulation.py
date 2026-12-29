"""D33 item 6: gradient accumulation equals the full batch.

D19: tokens per update are equal across arms, reached by accumulation. The
loss is a mean over *valid* tokens (positions >= 1, D6), so the correct
accumulated gradient is ``sum_k grad(sum of token losses in micro-batch k) /
N_total``. Averaging per-micro-batch means is wrong whenever micro-batches
hold different numbers of valid tokens (for example a short final micro-batch).
D17 clips the gradient norm at 1.0; clipping must act on the accumulated
gradient, once per update.

The interface is a function returning (sum of token losses, valid-token count)
for a micro-batch, so the same check can drive the production loss later.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

SumLossFn = Callable[[object], tuple[torch.Tensor, int]]


def full_batch_grads(params, sum_loss_fn: SumLossFn, batch) -> list[torch.Tensor]:
    s, n = sum_loss_fn(batch)
    return list(torch.autograd.grad(s / n, params))


def accumulated_grads(params, sum_loss_fn: SumLossFn, micro_batches: Sequence,
                      valid_counts: Sequence[int]) -> list[torch.Tensor]:
    """Reference accumulation: each micro-batch's token-loss *sum* / total count.

    ``valid_counts`` is known before any forward (it follows from the masks),
    so a single pass suffices.
    """
    n_total = sum(valid_counts)
    acc = [torch.zeros_like(p) for p in params]
    for mb in micro_batches:
        s, _ = sum_loss_fn(mb)
        for a, g in zip(acc, torch.autograd.grad(s / n_total, params)):
            a.add_(g)
    return acc


def train_step_accumulated(params, optimizer, sum_loss_fn: SumLossFn, micro_batches, valid_counts,
                           clip: float | None = 1.0) -> None:
    """One update: zero, accumulate via ``.backward()``, clip once, step."""
    optimizer.zero_grad(set_to_none=True)
    n_total = sum(valid_counts)
    for mb in micro_batches:
        s, _ = sum_loss_fn(mb)
        (s / n_total).backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(params, clip)
    optimizer.step()


def check_grad_accumulation(candidate_grads: Sequence[torch.Tensor],
                            full_grads: Sequence[torch.Tensor], rtol: float = 1e-10) -> float:
    """Return the max relative error; raise if above ``rtol``."""
    scale = max(float(g.abs().max()) for g in full_grads)
    err = max(float((a - b).abs().max()) for a, b in zip(candidate_grads, full_grads))
    assert err <= rtol * scale, f"accumulated gradient differs from full batch (rel {err / scale:.3e})"
    return err / scale

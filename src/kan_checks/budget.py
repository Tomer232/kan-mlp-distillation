"""D33 item 4: the budget counter equals the sum of ``requires_grad`` parameters.

D3: every tensor with ``requires_grad=True`` counts, each shared (tied) tensor
once; frozen buffers and frozen parameters are reported separately. D7 and
docs/students.md section 3: h is the largest width whose trainable parameters
are at or below the budget, subject to implementation constraints.

The tests compare the counter with hand counts and with the numbers already
published in docs/protocol.md (D3) and docs/students.md (width table), which
were computed before this code existed.
"""

from __future__ import annotations

from typing import Callable

from torch import nn

#: D3: 768*3072 + 3072 + 3072*768 + 768.
GPT2_SMALL_MLP_PARAMS = 4_722_432
GPT2_SMALL_BUDGETS = {0.25: 1_180_608, 0.50: 2_361_216, 1.00: 4_722_432}


def count_trainable(module: nn.Module) -> int:
    """Sum of numel over unique tensors with ``requires_grad`` (tied counted once)."""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():  # parameters() de-duplicates shared tensors
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def count_frozen(module: nn.Module) -> dict[str, int]:
    """Frozen parameters and buffers, reported separately from the budget (D3)."""
    frozen = sum(p.numel() for p in module.parameters() if not p.requires_grad)
    buffers = sum(b.numel() for b in module.buffers())
    return {"frozen_params": frozen, "buffers": buffers}


def mlp_params_analytic(d_in: int, hidden: int, d_out: int | None = None, bias: bool = True) -> int:
    d_out = d_in if d_out is None else d_out
    return d_in * hidden + hidden * d_out + ((hidden + d_out) if bias else 0)


def largest_width_at_or_below(budget: int, params_of_width: Callable[[int], int],
                              h_max: int, multiple_of: int = 1) -> tuple[int, int, float]:
    """Largest h (a multiple of ``multiple_of``, <= ``h_max``) with params <= budget.

    Assumes params are non-decreasing in h. Returns (h, params, relative mismatch).
    Linear scan from the top so no monotonic-bisection assumption hides an error.
    """
    h = (h_max // multiple_of) * multiple_of
    while h > 0:
        p = params_of_width(h)
        if p <= budget:
            return h, p, (budget - p) / budget
        h -= multiple_of
    raise ValueError("no width fits the budget")


def check_budget_counter(counter: Callable[[nn.Module], int], cases: list[tuple[nn.Module, int]]) -> None:
    """Each case is (module, hand-computed trainable count)."""
    for module, expected in cases:
        got = counter(module)
        assert got == expected, f"{type(module).__name__}: counter {got} != expected {expected}"

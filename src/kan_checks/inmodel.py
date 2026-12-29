"""D33 items 2 and 3: in-model MSE, gradient routing and frozen weights.

The toy uses the HF GPT-2 module path ``model.transformer.h[i].mlp``.
For production comparisons, adapt HF outputs to return logits and add
the D6 teacher bypass at position 0 to both replacement paths. The toy
only masks that position in the loss.

Reference pieces:

* :func:`capture_mlp_io` -- forward-hook capture of (``ln_2`` output, MLP
  output) pairs, the way the activation-extraction pipeline gathers stage-1
  pairs (D2, D5).
* :class:`StudentSlot` -- replaces ``transformer.h[i].mlp`` in stage 2 and
  implements D24: target = frozen original MLP on the input that actually
  reaches the slot; the MSE path sees a *detached* input (strictly local); the
  KL path uses the undetached input so KL back-propagates through intervening
  blocks and other students.
* :func:`stage2_terms` / :func:`stage2_loss` -- the D15/D24 loss on a toy
  model. A reference for tests, **not** the stage-2 trainer.

Checks, each taking the candidate implementation as an argument:

* :func:`check_inmodel_mse_matches_offline` (item 2)
* :func:`check_mse_path_is_local` and :func:`check_kl_path_matches_plain_substitution` (item 3)
* :func:`check_only_students_change` (item 3)

Their expectations are computed independently of :class:`StudentSlot`: by hook
capture on the unmodified teacher, and by plain substitution of the student as
``mlp`` with ordinary autograd.
"""

from __future__ import annotations

import copy
from typing import Callable, Mapping

import torch
from torch import nn

from .kl import kl_chunked


def get_blocks(model: nn.Module):
    return model.transformer.h


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over dimensions and unmasked tokens (D15)."""
    sq = (pred - target).pow(2).mean(dim=-1)
    m = mask.to(sq.dtype)
    return (sq * m).sum() / m.sum()


@torch.no_grad()
def capture_mlp_io(model: nn.Module, block_idx: int, input_ids: torch.Tensor):
    """Return (mlp input, mlp output) for one block via a forward hook."""
    store = {}

    def hook(_mod, args, output):
        store["x"] = args[0].detach().clone()
        store["y"] = output.detach().clone()

    handle = get_blocks(model)[block_idx].mlp.register_forward_hook(hook)
    try:
        model(input_ids)
    finally:
        handle.remove()
    return store["x"], store["y"]


class StudentSlot(nn.Module):
    """Stage-2 replacement for ``transformer.h[i].mlp`` (D2, D24).

    ``mode``: ``"mse"`` (alpha = 0; one student forward on the detached input,
    whose output also feeds the rest of the forward), ``"kl"`` (alpha = 1), or
    ``"both"`` (0 < alpha < 1; two student forwards, one per path).
    """

    def __init__(self, student: nn.Module, original_mlp: nn.Module):
        super().__init__()
        self.student = student
        self.original = original_mlp
        for p in self.original.parameters():
            p.requires_grad_(False)
        self.mode = "both"
        self.last: dict = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target = self.original(x.detach())
        self.last = {"input": x, "target": target}
        if self.mode in ("mse", "both"):
            local = self.student(x.detach())
            self.last["local_out"] = local
            if self.mode == "mse":
                return local
        return self.student(x)


def install_students(teacher: nn.Module, students: Mapping[int, nn.Module],
                     slot_cls=StudentSlot) -> tuple[nn.Module, dict[int, nn.Module]]:
    """Deep-copy the teacher and put a slot at each replaced block."""
    modified = copy.deepcopy(teacher)
    slots = {}
    for i, student in students.items():
        blk = get_blocks(modified)[i]
        slot = slot_cls(student, blk.mlp)
        blk.mlp = slot
        slots[i] = slot
    return modified, slots


def stage2_terms(teacher, modified, slots, input_ids, mask, alpha: float,
                 chunk_size: int = 5) -> dict:
    """Per-block MSE terms and KL for one batch (D15, D24, D6 mask)."""
    mode = "mse" if alpha == 0 else ("kl" if alpha == 1 else "both")
    for slot in slots.values():
        slot.mode = mode
    out: dict = {"mse_terms": {}, "kl": None}
    if alpha == 0:
        # D21: MSE-only steps stop after the last replaced block; no logits.
        modified(input_ids, stop_after_block=max(slots))
    else:
        logits_s = modified(input_ids)
        with torch.no_grad():
            logits_t = teacher(input_ids)
        out["kl"] = kl_chunked(logits_t, logits_s, mask, chunk_size)
    if alpha < 1:
        for i, slot in slots.items():
            out["mse_terms"][i] = masked_mse(slot.last["local_out"], slot.last["target"], mask)
    return out


def stage2_loss(terms: dict, alpha: float, m0: Mapping[int, float], k0: float) -> torch.Tensor:
    """L = (1-alpha) * mean_i(MSE_i / m0_i) + alpha * KL / k0  (D15, D24)."""
    loss = 0.0
    if alpha < 1:
        mse = sum(v / m0[i] for i, v in terms["mse_terms"].items()) / len(terms["mse_terms"])
        loss = loss + (1 - alpha) * mse
    if alpha > 0:
        loss = loss + alpha * terms["kl"] / k0
    return loss


# --------------------------------------------------------------------------
# Item 2
# --------------------------------------------------------------------------

InModelMSEFn = Callable[[nn.Module, int, nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]


def reference_inmodel_mse(teacher, block_idx, student, input_ids, mask) -> torch.Tensor:
    modified, slots = install_students(teacher, {block_idx: student})
    return stage2_terms(teacher, modified, slots, input_ids, mask, alpha=0.0)["mse_terms"][block_idx]


def check_inmodel_mse_matches_offline(inmodel_mse_fn: InModelMSEFn, teacher, block_idx, student,
                                      input_ids, mask, rtol: float = 1e-12) -> dict:
    """Item 2: alpha = 0, one block: in-model MSE == offline MSE on the same tokens.

    The offline side uses hook capture on the *unmodified* teacher, i.e. what
    the extraction pipeline would store, then evaluates the student on it.
    """
    x_off, y_off = capture_mlp_io(teacher, block_idx, input_ids)
    with torch.no_grad():
        offline = float(masked_mse(student(x_off), y_off, mask))
        inmodel = float(inmodel_mse_fn(teacher, block_idx, student, input_ids, mask))
    rel = abs(inmodel - offline) / max(abs(offline), 1e-300)
    assert rel <= rtol, f"in-model MSE {inmodel} != offline MSE {offline} (rel {rel:.3e})"
    return {"offline": offline, "inmodel": inmodel, "rel_diff": rel}


# --------------------------------------------------------------------------
# Item 3
# --------------------------------------------------------------------------

TermsFn = Callable[[float], dict]


def _grads(output: torch.Tensor, params: list[torch.Tensor]) -> list[torch.Tensor]:
    gs = torch.autograd.grad(output, params, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]


def _max_abs(ts) -> float:
    return max(float(t.abs().max()) for t in ts) if ts else 0.0


def check_mse_path_is_local(terms_fn: TermsFn, students: Mapping[int, nn.Module],
                            modified: nn.Module, teacher: nn.Module, alpha: float,
                            mask: torch.Tensor, rtol: float = 1e-10) -> dict:
    """D24: block j's MSE term reaches only student j, with the D24 target.

    ``terms_fn(alpha)`` runs a forward on ``modified`` and returns
    ``{"mse_terms": {j: tensor}, ...}``. The expected value and gradient for
    student j are rebuilt from hook-captured inputs of ``modified`` itself:
    ``masked_mse(student_j(x_j.detach()), original_j(x_j))``, where
    ``original_j`` is the teacher's own MLP at block j.
    """
    # Capture the input that actually reaches each slot, independently of the slot code.
    captured = {}
    handles = []
    for j in students:
        def hook(_m, args, _out, j=j):
            captured[j] = args[0].detach().clone()
        handles.append(get_blocks(modified)[j].mlp.register_forward_hook(hook))
    try:
        terms = terms_fn(alpha)
    finally:
        for h in handles:
            h.remove()

    report = {}
    for j, term_j in terms["mse_terms"].items():
        original_j = get_blocks(teacher)[j].mlp
        x_j = captured[j]
        exp_val = masked_mse(students[j](x_j), original_j(x_j).detach(), mask)
        rel = abs(float(term_j.detach()) - float(exp_val.detach())) / max(abs(float(exp_val.detach())), 1e-300)
        assert rel <= rtol, f"block {j}: MSE term {float(term_j.detach())} != local reference {float(exp_val.detach())} " \
                            "(target must be the original MLP on the actual input, D24)"
        exp_grads = _grads(exp_val, list(students[j].parameters()))
        for i, st in students.items():
            g = _grads(term_j, list(st.parameters()))
            if i == j:
                err = max(float((a - b).abs().max()) for a, b in zip(g, exp_grads))
                scale = _max_abs(exp_grads)
                assert err <= 1e3 * rtol * max(scale, 1e-300), f"block {j}: own gradient differs (err {err})"
            else:
                leak = _max_abs(g)
                assert leak == 0.0, f"MSE term of block {j} sends gradient {leak:.3e} to student {i} (D24)"
        report[j] = {"value": float(term_j.detach()), "rel_err": rel}
    return report


def plain_substitution(teacher: nn.Module, students: Mapping[int, nn.Module]) -> nn.Module:
    """Toy replacement at every position. Add the D6 bypass before production use."""
    model = copy.deepcopy(teacher)
    for i, st in students.items():
        get_blocks(model)[i].mlp = st
    return model


def check_kl_path_matches_plain_substitution(terms_fn: TermsFn, teacher, students, input_ids, mask,
                                             alpha: float = 0.5, rtol: float = 1e-9) -> dict:
    """D24: the KL term's gradient for every student equals ordinary autograd
    through a model where the students simply replace the MLPs. This catches a
    KL path that is cut anywhere (e.g. a detached student input), which a
    "gradient is non-zero" check would miss because of the residual stream.
    """
    terms = terms_fn(alpha)
    plain = plain_substitution(teacher, students)
    with torch.no_grad():
        logits_t = teacher(input_ids)
    ref_kl = kl_chunked(logits_t, plain(input_ids), mask, chunk_size=10 ** 9)
    report = {}
    got_v, ref_v = float(terms["kl"].detach()), float(ref_kl.detach())
    rel_val = abs(got_v - ref_v) / abs(ref_v)
    assert rel_val <= rtol, f"KL value {got_v} != plain substitution {ref_v}"
    for i, st in students.items():
        params = list(st.parameters())
        g = _grads(terms["kl"], params)
        r = _grads(ref_kl, params)
        scale = _max_abs(r)
        assert scale > 0, f"student {i}: reference KL gradient is zero; test case is degenerate"
        err = max(float((a - b).abs().max()) for a, b in zip(g, r))
        assert err <= 1e3 * rtol * scale, f"student {i}: KL gradient differs from plain substitution " \
                                          f"(err {err:.3e}, scale {scale:.3e})"
        report[i] = {"grad_scale": scale, "grad_err": err}
    return report


def snapshot_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """All parameters and buffers, by name, cloned."""
    snap = {f"param:{n}": p.detach().clone() for n, p in model.named_parameters(remove_duplicate=False)}
    snap.update({f"buffer:{n}": b.detach().clone() for n, b in model.named_buffers()})
    return snap


def check_only_students_change(model: nn.Module, before: dict[str, torch.Tensor],
                               student_prefixes: list[str]) -> dict:
    """Item 3: after stage-2 updates, every tensor outside the students is
    bitwise unchanged, every student tensor changed, and no frozen parameter
    holds a gradient."""
    after = snapshot_state(model)
    assert after.keys() == before.keys(), "parameter/buffer set changed"
    is_student = lambda name: any(name.split(":", 1)[1].startswith(p) for p in student_prefixes)
    changed = {k for k in after if not torch.equal(after[k], before[k])}
    illegal = sorted(k for k in changed if not is_student(k))
    assert not illegal, f"non-student tensors changed: {illegal}"
    student_params = [k for k in after if k.startswith("param:") and is_student(k)]
    assert student_params, "no student parameters found under the given prefixes"
    unchanged = sorted(k for k in student_params if k not in changed)
    assert not unchanged, f"student parameters did not change: {unchanged}"
    with_grad = sorted(n for n, p in model.named_parameters()
                       if not any(n.startswith(pre) for pre in student_prefixes)
                       and p.grad is not None and bool(p.grad.abs().max() > 0))
    assert not with_grad, f"frozen parameters received gradient: {with_grad}"
    return {"changed": sorted(changed)}

"""REFERENCE-ONLY tests for protocol D33 items 2-7 and 9-11 (synthetic cases).

These tests exercise ``src/kan_checks`` on a tiny GPT-2-shaped toy model in
float64 on CPU. Tests include deliberately broken variants ("mutants")
to show which errors the checks detect. The bitwise repeatability check
compares repeated runs directly.

Passing this file does NOT mean D33 is satisfied. D33 needs the production
code (GPT-2, real extraction, real trainer, real evaluator, KAN students) to
pass the corresponding checks. See the coverage table in
``src/kan_checks/__init__.py``.

Run:  .venv/Scripts/python.exe -B -m pytest tests/test_d33.py
  or: PYTHONPATH=src python -m unittest tests.test_d33   (from the repo root)
"""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import kan_checks  # noqa: E402
from kan_checks import accumulation, budget, evaluator, flops, inmodel, kl, repro  # noqa: E402
from kan_checks.toy import (ToyGPT, ToyMLP, bos_windows, make_toy_student,  # noqa: E402
                            make_toy_teacher, positions_ge1_mask)

assert kan_checks.REFERENCE_ONLY

D, H_TEACHER, VOCAB = 16, 64, 37


def _setup(n_layer=3, batch=3, length=12, seed=0):
    teacher = make_toy_teacher(seed=seed, n_layer=n_layer, d=D, hidden=H_TEACHER, vocab=VOCAB)
    ids = bos_windows(batch, length, VOCAB, seed=seed + 1)
    mask = positions_ge1_mask(batch, length)
    return teacher, ids, mask


# ==========================================================================
# Item 2: alpha = 0, one block: in-model MSE equals offline MSE
# ==========================================================================

class TestRefD33Item2InModelVsOfflineMSE(unittest.TestCase):

    def test_reference_passes_every_block(self):
        teacher, ids, mask = _setup()
        student = make_toy_student(D, 24, seed=5)
        for block in range(3):
            rep = inmodel.check_inmodel_mse_matches_offline(
                inmodel.reference_inmodel_mse, teacher, block, student, ids, mask)
            self.assertGreater(rep["offline"], 0.0)

    def test_mutant_including_position0_fails(self):
        teacher, ids, mask = _setup()
        student = make_toy_student(D, 24, seed=5)

        def mutant(t, b, s, i, m):
            return inmodel.reference_inmodel_mse(t, b, s, i, torch.ones_like(m))

        with self.assertRaises(AssertionError):
            inmodel.check_inmodel_mse_matches_offline(mutant, teacher, 1, student, ids, mask)

    def test_mutant_wrong_block_fails(self):
        teacher, ids, mask = _setup()
        student = make_toy_student(D, 24, seed=5)

        def mutant(t, b, s, i, m):
            return inmodel.reference_inmodel_mse(t, (b + 1) % 3, s, i, m)

        with self.assertRaises(AssertionError):
            inmodel.check_inmodel_mse_matches_offline(mutant, teacher, 0, student, ids, mask)

    def test_mutant_residual_target_fails(self):
        """Target taken after the residual add instead of after c_proj (D2)."""
        teacher, ids, mask = _setup()
        student = make_toy_student(D, 24, seed=5)

        def mutant(t, b, s, i, m):
            x, _ = inmodel.capture_mlp_io(t, b, i)
            store = {}
            h = t.transformer.h[b].register_forward_hook(lambda _m, _a, out: store.update(out=out))
            with torch.no_grad():
                t(i)
            h.remove()
            return inmodel.masked_mse(s(x), store["out"], m)

        with self.assertRaises(AssertionError):
            inmodel.check_inmodel_mse_matches_offline(mutant, teacher, 1, student, ids, mask)


# ==========================================================================
# Item 3: gradient routing (D24) and frozen weights
# ==========================================================================

class _LeakyMSESlot(inmodel.StudentSlot):
    """Mutant: MSE path uses the undetached input."""

    def forward(self, x):
        with torch.no_grad():
            target = self.original(x.detach())
        out = self.student(x)
        self.last = {"input": x, "target": target, "local_out": out}
        return out


class _CutKLSlot(inmodel.StudentSlot):
    """Mutant: KL path detaches the student input."""

    def forward(self, x):
        with torch.no_grad():
            target = self.original(x.detach())
        local = self.student(x.detach())
        self.last = {"input": x, "target": target, "local_out": local}
        return local if self.mode == "mse" else self.student(x.detach())


class _CleanTargetSlot(inmodel.StudentSlot):
    """Mutant: target from the clean teacher input, not the actual input."""

    def forward(self, x):
        out = super().forward(x)
        with torch.no_grad():
            self.last["target"] = self.original(self.clean_x)
        return out


class TestRefD33Item3GradientRouting(unittest.TestCase):

    def setUp(self):
        self.teacher, self.ids, self.mask = _setup(n_layer=4)
        self.blocks = (1, 2, 3)  # three contiguous replaced blocks (D23)

    def _students(self):
        return {b: make_toy_student(D, 20, seed=10 + b) for b in self.blocks}

    def _build(self, slot_cls=inmodel.StudentSlot):
        students = self._students()
        modified, slots = inmodel.install_students(self.teacher, students, slot_cls=slot_cls)
        terms_fn = lambda a: inmodel.stage2_terms(self.teacher, modified, slots, self.ids, self.mask, a)
        return students, modified, slots, terms_fn

    def test_reference_mse_path_is_local(self):
        students, modified, _slots, terms_fn = self._build()
        for alpha in (0.0, 0.25, 0.5):
            rep = inmodel.check_mse_path_is_local(terms_fn, students, modified, self.teacher, alpha, self.mask)
            self.assertEqual(set(rep), set(self.blocks))

    def test_reference_kl_path_reaches_every_student(self):
        students, _modified, _slots, terms_fn = self._build()
        for alpha in (0.5, 1.0):
            rep = inmodel.check_kl_path_matches_plain_substitution(
                terms_fn, self.teacher, students, self.ids, self.mask, alpha=alpha)
            self.assertTrue(all(r["grad_scale"] > 0 for r in rep.values()))

    def test_mutant_leaky_mse_path_fails(self):
        students, modified, _slots, terms_fn = self._build(_LeakyMSESlot)
        for alpha in (0.0, 0.5):
            with self.assertRaisesRegex(AssertionError, "sends gradient"):
                inmodel.check_mse_path_is_local(terms_fn, students, modified, self.teacher, alpha, self.mask)

    def test_mutant_cut_kl_path_fails(self):
        students, _modified, _slots, terms_fn = self._build(_CutKLSlot)
        with self.assertRaisesRegex(AssertionError, "KL gradient differs"):
            inmodel.check_kl_path_matches_plain_substitution(
                terms_fn, self.teacher, students, self.ids, self.mask, alpha=0.5)

    def test_mutant_clean_target_fails(self):
        students, modified, slots, terms_fn = self._build(_CleanTargetSlot)
        for b, slot in slots.items():
            slot.clean_x, _ = inmodel.capture_mlp_io(self.teacher, b, self.ids)
        with self.assertRaisesRegex(AssertionError, "target must be the original MLP"):
            inmodel.check_mse_path_is_local(terms_fn, students, modified, self.teacher, 0.5, self.mask)

    def _train(self, modified, terms_fn, params, steps=2, alpha=0.5):
        t0 = terms_fn(alpha)
        m0 = {i: float(v.detach()) for i, v in t0["mse_terms"].items()}
        k0 = float(t0["kl"].detach())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            inmodel.stage2_loss(terms_fn(alpha), alpha, m0, k0).backward()
            opt.step()

    def test_reference_only_students_change(self):
        students, modified, _slots, terms_fn = self._build()
        before = inmodel.snapshot_state(modified)
        params = [p for s in students.values() for p in s.parameters()]
        self._train(modified, terms_fn, params)
        prefixes = [f"transformer.h.{b}.mlp.student." for b in self.blocks]
        rep = inmodel.check_only_students_change(modified, before, prefixes)
        self.assertTrue(rep["changed"])
        # The tied embedding/LM head is among the tensors that must stay fixed.
        self.assertTrue(torch.equal(modified.lm_head.weight, before["param:lm_head.weight"]))

    def test_mutant_unfrozen_teacher_fails(self):
        students, modified, _slots, terms_fn = self._build()
        before = inmodel.snapshot_state(modified)
        for p in modified.parameters():
            p.requires_grad_(True)
        self._train(modified, terms_fn, list(modified.parameters()))
        prefixes = [f"transformer.h.{b}.mlp.student." for b in self.blocks]
        with self.assertRaisesRegex(AssertionError, "non-student tensors changed"):
            inmodel.check_only_students_change(modified, before, prefixes)


# ==========================================================================
# Item 4: budget counter
# ==========================================================================

class _Odd(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)                 # 15 trainable
        self.c = nn.Linear(4, 3, bias=False)
        self.c.weight = self.a.weight            # tied: +0
        self.ln = nn.LayerNorm(3)                # 6 trainable (counted, D3)
        self.frozen = nn.Linear(2, 2)            # 6 frozen
        for p in self.frozen.parameters():
            p.requires_grad_(False)
        self.register_buffer("grid", torch.zeros(10))  # 10 buffer


def _mutant_dup_counter(m):
    return sum(p.numel() for _, p in m.named_parameters(remove_duplicate=False) if p.requires_grad)


def _mutant_all_params(m):
    return sum(p.numel() for p in m.parameters())


def _mutant_with_buffers(m):
    return budget.count_trainable(m) + sum(b.numel() for b in m.buffers())


class TestRefD33Item4Budget(unittest.TestCase):

    def test_d3_numbers(self):
        self.assertEqual(budget.mlp_params_analytic(768, 3072), budget.GPT2_SMALL_MLP_PARAMS)
        self.assertEqual(budget.count_trainable(ToyMLP(768, 3072)), budget.GPT2_SMALL_MLP_PARAMS)
        for frac, b in budget.GPT2_SMALL_BUDGETS.items():
            self.assertEqual(b, round(frac * budget.GPT2_SMALL_MLP_PARAMS))

    def test_width_table_mlp_row_matches_students_md(self):
        """docs/students.md section 4: MLP widths 767 / 1,535 / 3,072, max mismatch 0.08%."""
        f = lambda h: budget.mlp_params_analytic(768, h)
        got = {}
        for frac, b in budget.GPT2_SMALL_BUDGETS.items():
            h, p, mismatch = budget.largest_width_at_or_below(b, f, h_max=4096)
            self.assertEqual(budget.count_trainable(ToyMLP(768, h)), p)  # analytic == counter
            got[frac] = (h, mismatch)
        self.assertEqual([got[k][0] for k in (0.25, 0.5, 1.0)], [767, 1535, 3072])
        self.assertEqual(round(100 * max(m for _, m in got.values()), 2), 0.08)

    def test_counter_tied_frozen_buffers(self):
        m = _Odd()
        budget.check_budget_counter(budget.count_trainable, [(m, 21)])
        self.assertEqual(budget.count_frozen(m), {"frozen_params": 6, "buffers": 10})

    def test_counter_on_tied_toy_gpt(self):
        v, n_pos, d, h, L = 37, 32, 16, 64, 3
        model = ToyGPT(vocab=v, n_pos=n_pos, d=d, hidden=h, n_layer=L)
        per_block = 2 * 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + (d * h + h + h * d + d)
        expected = v * d + n_pos * d + L * per_block + 2 * d  # lm_head tied: 0 extra
        budget.check_budget_counter(budget.count_trainable, [(model, expected)])

    def test_mutant_counters_fail(self):
        for bad in (_mutant_dup_counter, _mutant_all_params, _mutant_with_buffers):
            with self.subTest(bad=bad.__name__), self.assertRaises(AssertionError):
                budget.check_budget_counter(bad, [(_Odd(), 21)])


# ==========================================================================
# Item 5: KL
# ==========================================================================

def _kl_reverse(t, s, m):
    """Mutant: KL(p_s || p_t)."""
    log_pt, log_ps = F.log_softmax(t.detach(), -1), F.log_softmax(s, -1)
    per = (log_ps.exp() * (log_ps - log_pt)).sum(-1)
    return per[m].sum() / m.sum()


def _kl_temp2(t, s, m):
    return kl.kl_unchunked(t / 2, s / 2, m)


def _kl_ignore_mask(t, s, m):
    return kl.kl_unchunked(t, s, torch.ones_like(m))


def _kl_no_detach(t, s, m):
    log_pt = F.log_softmax(t, -1)
    log_ps = F.log_softmax(s, -1)
    per = F.kl_div(log_ps, log_pt, log_target=True, reduction="none").sum(-1)
    return per[m].sum() / m.sum()


def _kl_mean_of_chunk_means(t, s, m, cs):
    v = t.shape[-1]
    tf, sf, mf = t.reshape(-1, v), s.reshape(-1, v), m.reshape(-1)
    idx = mf.nonzero(as_tuple=True)[0]
    means = []
    for st in range(0, idx.numel(), cs):
        sel = idx[st:st + cs]
        means.append(F.kl_div(F.log_softmax(sf[sel], -1), F.log_softmax(tf[sel].detach(), -1),
                              log_target=True, reduction="batchmean"))
    return torch.stack(means).mean()


class TestRefD33Item5KL(unittest.TestCase):

    def test_closed_form_constant(self):
        manual = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
        self.assertAlmostEqual(kl.CLOSED_FORM_FORWARD_KL, manual, places=15)

    def test_implementations_pass_battery(self):
        for name, fn in [("reference", kl.kl_reference_float64),
                         ("unchunked", kl.kl_unchunked),
                         ("chunked4", lambda t, s, m: kl.kl_chunked(t, s, m, 4))]:
            with self.subTest(name):
                kl.check_kl_function(fn)

    def test_fp32_path(self):
        kl.check_kl_function(kl.kl_unchunked, dtype=torch.float32, rtol=2e-5)

    def test_chunked_equals_unchunked(self):
        kl.check_chunking_invariance(kl.kl_chunked)

    def test_chunked_from_hidden_values_and_grads(self):
        g = torch.Generator().manual_seed(3)
        b, n, d, v = 2, 9, 8, 29
        w = torch.randn(v, d, generator=g, dtype=torch.float64)
        ht = torch.randn(b, n, d, generator=g, dtype=torch.float64)
        hs0 = torch.randn(b, n, d, generator=g, dtype=torch.float64)
        mask = positions_ge1_mask(b, n)
        hs_ref = hs0.clone().requires_grad_(True)
        ref = kl.kl_reference_float64(ht @ w.t(), hs_ref @ w.t(), mask)
        ref.backward()
        for cs in (1, 5, 100):
            for ckpt in (False, True):
                with self.subTest(chunk=cs, checkpoint=ckpt):
                    hs = hs0.clone().requires_grad_(True)
                    val = kl.kl_chunked_from_hidden(hs, ht, w, mask, cs, use_checkpoint=ckpt)
                    val.backward()
                    self.assertAlmostEqual(float(val.detach()), float(ref.detach()), delta=1e-12 * abs(float(ref.detach())))
                    self.assertTrue(torch.allclose(hs.grad, hs_ref.grad, rtol=1e-10, atol=1e-14))

    def test_mutants_fail_battery(self):
        for name, fn in [("reverse", _kl_reverse), ("temperature2", _kl_temp2),
                         ("ignores_mask", _kl_ignore_mask), ("no_detach", _kl_no_detach)]:
            with self.subTest(name), self.assertRaises(AssertionError):
                kl.check_kl_function(fn)

    def test_mutant_mean_of_chunk_means_fails(self):
        with self.assertRaises(AssertionError):
            kl.check_chunking_invariance(_kl_mean_of_chunk_means)


# ==========================================================================
# Item 6: gradient accumulation
# ==========================================================================

class TestRefD33Item6Accumulation(unittest.TestCase):

    def setUp(self):
        self.teacher, self.ids, self.mask = _setup(n_layer=3, batch=6, length=12)
        self.student = make_toy_student(D, 20, seed=21)
        self.modified, self.slots = inmodel.install_students(self.teacher, {1: self.student})
        self.alpha = 0.5
        t0 = inmodel.stage2_terms(self.teacher, self.modified, self.slots, self.ids, self.mask, self.alpha)
        self.m0 = {1: float(t0["mse_terms"][1].detach())}
        self.k0 = float(t0["kl"].detach())
        self.params = list(self.student.parameters())

    def sum_loss(self, rows):
        ids, mask = self.ids[rows], self.mask[rows]
        terms = inmodel.stage2_terms(self.teacher, self.modified, self.slots, ids, mask, self.alpha)
        n = int(mask.sum())
        return inmodel.stage2_loss(terms, self.alpha, self.m0, self.k0) * n, n

    def _split(self, sizes):
        rows, start = [], 0
        for s in sizes:
            rows.append(list(range(start, start + s)))
            start += s
        return rows

    def test_reference_matches_full_batch(self):
        full = accumulation.full_batch_grads(self.params, self.sum_loss, list(range(6)))
        for sizes in ([6], [3, 3], [4, 2], [1] * 6, [5, 1]):
            with self.subTest(sizes=sizes):
                mbs = self._split(sizes)
                counts = [int(self.mask[r].sum()) for r in mbs]
                acc = accumulation.accumulated_grads(self.params, self.sum_loss, mbs, counts)
                accumulation.check_grad_accumulation(acc, full)

    def _mean_of_means(self, sizes):
        mbs = self._split(sizes)
        acc = [torch.zeros_like(p) for p in self.params]
        for r in mbs:
            s, n = self.sum_loss(r)
            for a, g in zip(acc, torch.autograd.grad(s / n / len(mbs), self.params)):
                a.add_(g)
        return acc

    def test_mutant_mean_of_means_fails_on_unequal_counts(self):
        full = accumulation.full_batch_grads(self.params, self.sum_loss, list(range(6)))
        # Equal micro-batches: the shortcut happens to agree (the check is not trigger-happy) ...
        accumulation.check_grad_accumulation(self._mean_of_means([3, 3]), full)
        # ... but with a short final micro-batch it is wrong, and the check says so.
        with self.assertRaises(AssertionError):
            accumulation.check_grad_accumulation(self._mean_of_means([5, 1]), full)

    def _step(self, sizes, clip, per_micro_clip=False):
        student = copy.deepcopy(self.student)
        modified, slots = inmodel.install_students(self.teacher, {1: student})
        params = list(student.parameters())
        opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)

        def sum_loss(rows):
            ids, mask = self.ids[rows], self.mask[rows]
            terms = inmodel.stage2_terms(self.teacher, modified, slots, ids, mask, self.alpha)
            n = int(mask.sum())
            return inmodel.stage2_loss(terms, self.alpha, self.m0, self.k0) * n, n

        mbs = self._split(sizes)
        counts = [int(self.mask[r].sum()) for r in mbs]
        if not per_micro_clip:
            accumulation.train_step_accumulated(params, opt, sum_loss, mbs, counts, clip=clip)
        else:  # mutant: clip each micro-batch's contribution
            opt.zero_grad(set_to_none=True)
            acc = [torch.zeros_like(p) for p in params]
            for r in mbs:
                s, _ = sum_loss(r)
                gs = list(torch.autograd.grad(s / sum(counts), params))
                norm = torch.sqrt(sum(g.pow(2).sum() for g in gs))
                scale = min(1.0, clip / float(norm))
                for a, g in zip(acc, gs):
                    a.add_(g * scale)
            for p, a in zip(params, acc):
                p.grad = a
            opt.step()
        return [p.detach().clone() for p in params]

    def test_optimizer_step_with_clipping(self):
        full = accumulation.full_batch_grads(self.params, self.sum_loss, list(range(6)))
        norm = float(torch.sqrt(sum(g.pow(2).sum() for g in full)))
        clip = norm / 10  # make sure clipping is active
        ref = self._step([6], clip)
        accumulation.check_grad_accumulation(self._step([4, 2], clip), ref, rtol=1e-10)
        with self.assertRaises(AssertionError):
            accumulation.check_grad_accumulation(self._step([4, 2], clip, per_micro_clip=True), ref, rtol=1e-10)


# ==========================================================================
# Item 7: evaluator
# ==========================================================================

def _windows_mutant_fixed_target_len(n, window, stride):
    """Mutant: every later window scores its last `stride` tokens, even the last one."""
    span, out, k = window - 1, [], 0
    while True:
        start = k * stride
        end = min(start + span, n)
        out.append((start, end, 0 if k == 0 else max(start, end - stride)))
        if end >= n:
            return out
        k += 1


class TestRefD33Item7Evaluator(unittest.TestCase):

    def setUp(self):
        self.model = make_toy_teacher(seed=4, n_layer=2, d=D, hidden=32, vocab=VOCAB, n_pos=32)
        self.bos = 0

    def _article(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(1, VOCAB, (n,), generator=g)

    def test_d25_windows_cover_each_target_once(self):
        for n in list(range(1, 40)) + [1023, 1024, 1535, 1536, 2047, 2048, 5000]:
            w = evaluator.strided_windows(n, 1024, 512)
            self.assertEqual(evaluator.coverage_counts(n, w), [1] * n, f"n={n}")
            self.assertEqual(w[0][0], 0)
            self.assertEqual(w[0][2], 0)  # first window scores everything it holds
            for start, end, score_start in w:
                self.assertLessEqual(end - start, 1023)  # BOS + at most 1023 tokens
            for start, end, score_start in w[1:-1]:
                self.assertEqual(end - score_start, 512)  # later windows: last 512 new tokens
        self.assertEqual(evaluator.strided_windows(1535, 1024, 512), [(0, 1023, 0), (512, 1535, 1023)])

    def test_mutant_windows_double_score(self):
        w = _windows_mutant_fixed_target_len(30, 8, 3)
        self.assertNotEqual(evaluator.coverage_counts(30, w), [1] * 30)

    def test_strided_nll_matches_brute_force(self):
        for n in (1, 5, 7, 8, 13, 20, 29):
            tokens = self._article(n, seed=n)
            got = evaluator.strided_article_nll(self.model, tokens, self.bos, window=8, stride=3)
            ref = evaluator.brute_force_article_nll(self.model, tokens, self.bos, window=8, stride=3)
            self.assertEqual(got[1], ref[1])
            self.assertAlmostEqual(got[0], ref[0], delta=1e-9 * ref[0])

    def test_mutant_windows_disagree_with_brute_force(self):
        tokens = self._article(20, seed=20)
        ref = evaluator.brute_force_article_nll(self.model, tokens, self.bos, window=8, stride=3)
        bad = evaluator.strided_article_nll(self.model, tokens, self.bos, window=8, stride=3,
                                            windows_fn=_windows_mutant_fixed_target_len)
        self.assertNotEqual(bad[1], ref[1])

    def test_corpus_nll_is_token_weighted(self):
        arts = [evaluator.strided_article_nll(self.model, self._article(n, 100 + n), self.bos, 8, 3)
                for n in (3, 25)]
        tok_weighted = evaluator.corpus_nll(arts)
        self.assertAlmostEqual(tok_weighted, (arts[0][0] + arts[1][0]) / 28, places=12)
        mean_of_means = (arts[0][0] / 3 + arts[1][0] / 25) / 2
        self.assertGreater(abs(tok_weighted - mean_of_means), 1e-6)

    def test_hf_recipe_coverage_and_single_window_equality(self):
        for n in (5, 7, 20, 29):
            tokens = self._article(n, seed=200 + n)
            ids = torch.cat([tokens.new_tensor([self.bos]), tokens])
            nll_hf, cnt_hf, labelled = evaluator.hf_strided_nll(self.model, ids, max_length=8, stride=3)
            ours = evaluator.strided_article_nll(self.model, tokens, self.bos, window=8, stride=3)
            self.assertEqual(sorted(labelled), list(range(1, n + 1)))  # same targets, once each
            if n + 1 <= 8:  # one window: identical contexts, identical numbers
                self.assertEqual(cnt_hf, ours[1])
                self.assertAlmostEqual(nll_hf, ours[0], delta=1e-10 * ours[0])
            else:
                # Documented discrepancy of the recipe as transcribed: it subtracts one
                # token per window for the label shift, though only the first window
                # loses one. Real-data comparison is "within tolerance" (D33.7).
                hf_windows = 0
                for begin in range(0, n + 1, 3):
                    hf_windows += 1
                    if min(begin + 8, n + 1) == n + 1:
                        break
                self.assertGreaterEqual(hf_windows, 2)
                self.assertEqual(ours[1] - cnt_hf, hf_windows - 1)

    def test_lambada_rule_two_ways(self):
        g = torch.Generator().manual_seed(9)
        checked = 0
        for trial in range(25):
            ctx = torch.randint(1, VOCAB, (int(torch.randint(3, 10, (1,), generator=g)),), generator=g)
            # Greedy continuation -> correct under both implementations.
            cont = ctx.clone()
            for _ in range(3):
                cont = torch.cat([cont, self.model(cont.unsqueeze(0))[0, -1].argmax().view(1)])
            target = cont[len(ctx):]
            self.assertTrue(evaluator.lambada_correct_teacher_forced(self.model, ctx, target))
            self.assertTrue(evaluator.lambada_correct_greedy_decode(self.model, ctx, target))
            # Second token wrong: incorrect, although a first-token-only rule would accept it.
            bad = target.clone()
            bad[1] = 1 + int(bad[1]) % (VOCAB - 1)  # any token other than the greedy one
            self.assertFalse(evaluator.lambada_correct_teacher_forced(self.model, ctx, bad))
            self.assertFalse(evaluator.lambada_correct_greedy_decode(self.model, ctx, bad))
            first_only = int(self.model(ctx.unsqueeze(0))[0, -1].argmax()) == int(bad[0])
            self.assertTrue(first_only)
            # Random targets: the two implementations must agree.
            rnd = torch.randint(1, VOCAB, (2,), generator=g)
            self.assertEqual(evaluator.lambada_correct_teacher_forced(self.model, ctx, rnd),
                             evaluator.lambada_correct_greedy_decode(self.model, ctx, rnd))
            checked += 1
        self.assertEqual(checked, 25)


# ==========================================================================
# Item 9: FLOP counting
# ==========================================================================

class TestRefD33Item9Flops(unittest.TestCase):

    def test_matmul_2mnk(self):
        for m, n, k in [(1, 1, 1), (3, 5, 7), (64, 768, 3072)]:
            counted, analytic = flops.matmul_flops_check(m, n, k)
            self.assertEqual(counted, analytic)

    def test_counter_ignores_elementwise(self):
        """Why D21 needs explicit formulas: the counter gives GELU zero FLOPs."""
        x = torch.randn(10, 10)
        self.assertEqual(flops.count_flops(lambda: F.gelu(x, approximate="tanh"))[0], 0)

    def _train_step(self, mlp, x, target):
        def fn():
            loss = (mlp(x) - target).pow(2).mean()
            loss.backward()
        return fn

    def test_mlp_student_train_step_reconciles(self):
        for t, d, h in [(5, 7, 11), (4, 768, 767)]:
            for x_grad in (False, True):
                with self.subTest(t=t, d=d, h=h, input_requires_grad=x_grad):
                    mlp = ToyMLP(d, h)
                    x = torch.randn(t, d, requires_grad=x_grad)
                    target = torch.randn(t, d)
                    counted, _ = flops.count_flops(self._train_step(mlp, x, target))
                    analytic = flops.mlp_train_step_flops_analytic(t, d, h, input_requires_grad=x_grad)
                    self.assertEqual(counted, analytic["total"])
                    fwd, _ = flops.count_flops(lambda: mlp(x.detach()))
                    self.assertEqual(fwd, analytic["forward"])

    def test_mutant_analytic_formula_fails(self):
        """Counting the layer-1 input gradient when the input is detached is wrong."""
        mlp, x, target = ToyMLP(7, 11), torch.randn(5, 7), torch.randn(5, 7)
        counted, _ = flops.count_flops(self._train_step(mlp, x, target))
        wrong = flops.mlp_train_step_flops_analytic(5, 7, 11, input_requires_grad=True)["total"]
        self.assertNotEqual(counted, wrong)

    def test_toy_forward_full_and_truncated(self):
        teacher, ids, _ = _setup(n_layer=3, batch=2, length=10)
        cfg = dict(tokens_per_seq=10, batch=2, d=D, hidden=H_TEACHER, vocab=VOCAB, n_layer=3)
        full, _ = flops.count_flops(lambda: teacher(ids))
        self.assertEqual(full, flops.toy_forward_flops_analytic(**cfg))
        for stop in range(3):
            trunc, _ = flops.count_flops(lambda: teacher(ids, stop_after_block=stop))
            self.assertEqual(trunc, flops.toy_forward_flops_analytic(**cfg, stop_after_block=stop))
        last, _ = flops.count_flops(lambda: teacher(ids, stop_after_block=2))
        self.assertEqual(full - last, 2 * 2 * 10 * D * VOCAB)  # D21: MSE-only step skips logits

    def test_a2_flop_match(self):
        self.assertEqual(flops.a2_updates_for_flop_match(1000, 300), (3, 900, -0.1))
        self.assertEqual(flops.a2_updates_for_flop_match(1000, 400)[0], 2)  # tie -> fewer
        self.assertEqual(flops.a2_updates_for_flop_match(1100, 400)[0], 3)
        self.assertEqual(flops.a2_updates_for_flop_match(1000, 300, min_updates=5)[0], 5)


# ==========================================================================
# Items 10 and 11: resume, A1/A2 prefix, determinism
# ==========================================================================

class TestRefD33Item10ResumeAndPrefix(unittest.TestCase):

    def test_resume_equals_uninterrupted(self):
        with tempfile.TemporaryDirectory() as d:
            for split in (1, 3, 7, 11):
                with self.subTest(split=split):
                    repro.check_resume_equivalence(repro.RunConfig(), 12, split, Path(d) / f"c{split}.pt")

    def test_resume_mutants_fail(self):
        with tempfile.TemporaryDirectory() as d:
            for flag in ("ckpt_optimizer", "ckpt_scheduler", "ckpt_rng"):
                with self.subTest(missing=flag), self.assertRaises(AssertionError):
                    cfg = repro.RunConfig(**{flag: False})
                    repro.check_resume_equivalence(cfg, 12, 2, Path(d) / f"{flag}.pt")

    def test_a1_equals_a2_prefix_with_constant_lr(self):
        cfg = repro.RunConfig(schedule="constant")
        self.assertEqual(repro.check_a1_a2_prefix(cfg, cfg, n=8, m=15), "equal")

    def test_prefix_not_applicable_with_horizon_dependent_lr(self):
        a1 = repro.RunConfig(schedule="cosine", horizon=8)
        a2 = repro.RunConfig(schedule="cosine", horizon=15)
        self.assertEqual(repro.check_a1_a2_prefix(a1, a2, n=8, m=15), "not_applicable")
        # And the states really do differ, so the precondition matters.
        torch.manual_seed(7)
        r1 = repro.ReferenceRun(a1)
        r1.run(8)
        torch.manual_seed(7)
        r2 = repro.ReferenceRun(a2)
        snap = r2.run(15, snapshot_at=8)
        self.assertFalse(all(torch.equal(r1.params()[k], snap[k]) for k in snap))

    def test_prefix_check_catches_different_data(self):
        with self.assertRaises(AssertionError):
            repro.check_a1_a2_prefix(repro.RunConfig(seed=0), repro.RunConfig(seed=1), n=6, m=9)


class TestRefD33Item11Determinism(unittest.TestCase):

    def test_same_seed_bitwise_in_process(self):
        repro.check_bitwise_determinism(repro.RunConfig(), 10)

    def test_named_streams(self):
        seeds = {(s, n): repro.derive_seed(s, n) for s in (0, 1) for n in repro.STREAMS}
        self.assertEqual(len(set(seeds.values())), len(seeds))
        self.assertEqual(repro.derive_seed(0, "init"), repro.derive_seed(0, "init"))

    def test_paired_arms_share_init_and_data(self):
        """D27: A1(s) and A3(s) share init and data order; seeds differ."""
        a = repro.ReferenceRun(repro.RunConfig(seed=3, lr=1e-3))
        b = repro.ReferenceRun(repro.RunConfig(seed=3, lr=5e-3, schedule="cosine"))
        c = repro.ReferenceRun(repro.RunConfig(seed=4))
        self.assertEqual(repro.state_digest(a.params()), repro.state_digest(b.params()))
        self.assertNotEqual(repro.state_digest(a.params()), repro.state_digest(c.params()))
        self.assertTrue(torch.equal(a._batch()[0], b._batch()[0]))

    def test_diagnostics_do_not_shift_data_order(self):
        def final(cfg):
            torch.manual_seed(0)
            r = repro.ReferenceRun(cfg)
            r.run(9)
            return repro.state_digest(r.params())

        sep = [final(repro.RunConfig(diag_every=k)) for k in (2, 5)]
        self.assertEqual(sep[0], sep[1])
        shared = [final(repro.RunConfig(diag_every=k, shared_stream=True)) for k in (2, 5)]
        self.assertNotEqual(shared[0], shared[1])  # mutant: one shared stream

    def _subprocess(self, code_args, hashseed):
        env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONHASHSEED=str(hashseed))
        out = subprocess.run([sys.executable, "-B", *code_args], env=env, cwd=str(REPO),
                             capture_output=True, text=True, timeout=120, check=True)
        return out.stdout.strip()

    def test_bitwise_across_processes(self):
        d1 = self._subprocess(["-m", "kan_checks.repro", "3", "10"], hashseed=1)
        d2 = self._subprocess(["-m", "kan_checks.repro", "3", "10"], hashseed=2)
        self.assertEqual(d1, d2)
        self.assertEqual(len(d1), 64)
        # Same digest in this process (CPU), seeding as set_deterministic does.
        import random
        torch.manual_seed(3)
        random.seed(3)
        r = repro.ReferenceRun(repro.RunConfig(seed=3))
        r.run(10)
        self.assertEqual(repro.state_digest(r.full_state()), d1)

    def test_builtin_hash_would_not_be_stable(self):
        """Why derive_seed uses SHA-256: str hash() changes with PYTHONHASHSEED."""
        code = ["-c", "print(hash('data_order'))"]
        self.assertNotEqual(self._subprocess(code, 1), self._subprocess(code, 2))


if __name__ == "__main__":
    unittest.main()

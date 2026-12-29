"""Teacher hooks (D2), MLP substitution (D33.1), the float64 reference, and determinism.

Uses a tiny randomly initialised GPT-2 built with transformers' own GPT2LMHeadModel, so the
hook points and module paths are the real ones; only the sizes differ from GPT-2 small.
"""
import copy

import numpy as np
import pytest
import torch

from kmd import pins, reference_gpt2
from kmd.teacher import (blocks, check_teacher_structure, kl_teacher_student, logits, mlp_hooks, mlp_swap_check,
                         run_until, swap_mlp, validate_hooks)


@pytest.fixture
def ids():
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 50000, (2, 24), generator=g)
    x[:, 0] = pins.EOT_ID
    return x


def test_teacher_is_frozen_eval_eager(tiny_model):
    info = check_teacher_structure(tiny_model, expect_gpt2_small=False)
    assert info["attn_implementation"] == "eager" and info["n_layer"] == 3
    assert tiny_model.config.use_cache is False


def test_hook_validation_passes_on_all_layers(tiny_model, ids):
    report = validate_hooks(tiny_model, ids)
    assert set(report) == {0, 1, 2}
    for r in report.values():
        assert r["mlp_in_is_ln2_out"] == 0.0
        assert r["block_residual"] < 1e-5 and r["mlp_replay"] < 1e-5


def test_hook_validation_detects_a_wrong_capture_point(tiny_model, ids):
    """If something altered the MLP output after the hook point, check 4 would fail."""
    def corrupt(module, args, output):
        return output + 1.0
    h = blocks(tiny_model)[1].mlp.c_proj.register_forward_hook(corrupt)
    try:
        # c_proj is inside the MLP, so the pair stays consistent: validation still passes...
        validate_hooks(tiny_model, ids, [1])
    finally:
        h.remove()
    h = blocks(tiny_model)[1].register_forward_hook(lambda m, a, o: (o[0] + 1.0,) + tuple(o[1:])
                                                    if isinstance(o, tuple) else o + 1.0)
    try:
        # ...but a change between the MLP output and the block output breaks the residual check
        with pytest.raises(AssertionError, match="block_residual"):
            validate_hooks(tiny_model, ids, [1])
    finally:
        h.remove()


def test_mlp_swap_with_copy_is_exact_D33_1(tiny_model, ids):
    report = mlp_swap_check(tiny_model, ids)
    assert all(r["kl"] < 1e-6 and r["max_abs_logit_diff"] == 0.0 and r["mse"] == 0.0 for r in report.values())


def test_swap_with_perturbed_mlp_changes_logits_and_restores(tiny_model, ids):
    base = logits(tiny_model, ids)
    bad = copy.deepcopy(blocks(tiny_model)[0].mlp)
    with torch.no_grad():  # random, not constant: ln_2 outputs sum to zero, so a constant shift is a no-op
        bad.c_fc.weight.add_(0.05 * torch.randn(bad.c_fc.weight.shape, generator=torch.Generator().manual_seed(3)))
    original = blocks(tiny_model)[0].mlp
    with swap_mlp(tiny_model, 0, bad):
        assert blocks(tiny_model)[0].mlp is bad
        changed = logits(tiny_model, ids)
    assert blocks(tiny_model)[0].mlp is original
    assert kl_teacher_student(base, changed) > 1e-6
    assert torch.equal(logits(tiny_model, ids), base)


def test_stop_after_skips_later_layers(tiny_model, ids):
    seen = []
    with torch.inference_mode(), mlp_hooks(tiny_model, [0, 1, 2], lambda i, x, y: seen.append(i), stop_after=1):
        run_until(tiny_model, ids)
    assert seen == [0, 1]


def test_float64_reference_matches_hf_on_random_weights(tiny_model, tiny_model_dir):
    """The independent NumPy implementation agrees with transformers on random weights."""
    state = reference_gpt2.load_state(tiny_model_dir)
    seq = [pins.EOT_ID, 17, 4242, 999, 31000, 7, 7, 1234]
    ref = reference_gpt2.forward(state, seq, n_head=tiny_model.config.n_head,
                                 eps=tiny_model.config.layer_norm_epsilon)
    got = {}
    with torch.inference_mode(), mlp_hooks(tiny_model, [0, 1, 2],
                                           lambda i, x, y: got.update({i: (x[0].double().numpy(), y[0].double().numpy())})):
        hf = tiny_model(input_ids=torch.tensor([seq]), use_cache=False).logits[0].double().numpy()
    assert np.abs(hf - ref["logits"]).max() < 1e-4
    for i in range(3):
        np.testing.assert_allclose(got[i][0], ref["mlp_in"][i], atol=1e-5)
        np.testing.assert_allclose(got[i][1], ref["mlp_out"][i], atol=1e-5)
    assert abs(reference_gpt2.shifted_nll(hf, seq) - reference_gpt2.shifted_nll(ref["logits"], seq)) < 1e-5


def test_position_zero_input_is_identical_across_windows(tiny_model):
    """D6 premise: with <|endoftext|> at position 0 the block inputs there are one constant vector."""
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 50000, (4, 16), generator=g)
    x[:, 0] = pins.EOT_ID
    got = {}
    with torch.inference_mode(), mlp_hooks(tiny_model, [0, 1, 2], lambda i, a, b: got.update({i: (a, b)})):
        run_until(tiny_model, x)
    for a, b in got.values():
        assert torch.equal(a[:, 0], a[:1, 0].expand_as(a[:, 0]))
        assert torch.equal(b[:, 0], b[:1, 0].expand_as(b[:, 0]))


def test_teacher_forward_is_bitwise_deterministic_D33_11(tiny_model, ids):
    assert torch.equal(logits(tiny_model, ids), logits(tiny_model, ids))

"""Activation pairs (D5), position-0 diagnostics (D6), firewall (D30) and determinism (D33.11)."""
import numpy as np
import pytest
import torch

from conftest import TINY_WINDOW
from kmd import pins
from kmd.build import BuildConfig, build_pools, load_tokens
from kmd.extract import ExtractConfig, extract_pairs, load_pairs, select_positions, select_windows, verify_extraction
from kmd.owt import iter_documents
from kmd.pools import PoolMap
from kmd.teacher import mlp_hooks, run_until
from kmd.util import read_json

MAP = PoolMap({"s1_train": ((0, 450),), "s1_val": ((450, 600),), "s2_val": ((600, 700),),
               "owt_test": ((700, 750),), "s2_train": ((750, 1000),)})


@pytest.fixture
def build(local_corpus, fake_tokenizer, tmp_path):
    cfg = BuildConfig(target_windows={"s1_train": 20, "s1_val": 8, "s2_val": 4}, pool_map=MAP,
                      window=TINY_WINDOW, shards=local_corpus["shards"])
    return build_pools(cfg, iter_documents(local_corpus["opener"], local_corpus["shards"]), fake_tokenizer,
                       tmp_path / "owt", log=lambda *a: None)


def _cfg(**kw):
    base = dict(layers=[0, 1, 2], n_windows={"s1_train": 10, "s1_val": 4}, positions_per_window=6, batch_size=3)
    base.update(kw)
    return ExtractConfig(**base)


def test_selection_rules():
    w1 = select_windows(100, 10, seed=0, pool="s1_train")
    assert np.array_equal(w1, select_windows(100, 10, seed=0, pool="s1_train"))
    assert not np.array_equal(w1, select_windows(100, 10, seed=1, pool="s1_train"))
    assert not np.array_equal(w1, select_windows(100, 10, seed=0, pool="s1_val"))
    assert (np.diff(w1) > 0).all()
    p = select_positions(50, 64, 1024, seed=0, pool="s1_train")
    assert p.shape == (50, 64) and p.min() >= 1 and p.max() <= 1023
    assert (np.diff(p, axis=1) > 0).all()      # distinct and sorted
    dense = select_positions(3, 64, 1024, 0, "x", dense=True)
    assert dense.shape == (3, 1023) and dense[0, 0] == 1
    with pytest.raises(ValueError):
        select_windows(5, 6, 0, "s1_train")


def test_pairs_layout_and_values(tiny_model, build, tmp_path):
    final = extract_pairs(_cfg(), tiny_model, build, tmp_path / "pairs", log=lambda *a: None)
    meta = read_json(final / "extract.json")
    assert set(meta["hook_validation"]) == {"00", "01", "02"}
    tokens = load_tokens(build, "s1_train")
    x0, y0, index = load_pairs(final, "s1_train", 0)
    assert x0.dtype == np.float16 and x0.shape == (60, 32) and index.shape == (60, 2)
    assert index[:, 1].min() >= 1   # position 0 is never a pair (D6)
    # the same windows and positions serve every layer: one index file per split
    for layer in (1, 2):
        x, y, idx = load_pairs(final, "s1_train", layer)
        assert idx is not None and x.shape == x0.shape
    # stored values equal the fp32 hook values rounded to fp16, computed independently here
    win = index[::6, 0]
    ids = torch.from_numpy(tokens[win].astype(np.int64))
    got = {}
    with torch.inference_mode(), mlp_hooks(tiny_model, [0, 1, 2], lambda i, a, b: got.update({i: (a, b)})):
        run_until(tiny_model, ids)
    pos = torch.from_numpy(index[:, 1].astype(np.int64)).reshape(10, 6)
    for layer in range(3):
        x, y, _ = load_pairs(final, "s1_train", layer)
        a, b = got[layer]
        ref_x = torch.stack([a[r, pos[r]] for r in range(10)]).reshape(-1, 32).numpy().astype(np.float16)
        ref_y = torch.stack([b[r, pos[r]] for r in range(10)]).reshape(-1, 32).numpy().astype(np.float16)
        assert np.array_equal(np.asarray(x), ref_x) and np.array_equal(np.asarray(y), ref_y)


def test_replay_check_is_bitwise_D33_2_precursor(tiny_model, build, tmp_path):
    final = extract_pairs(_cfg(), tiny_model, build, tmp_path / "pairs", log=lambda *a: None)
    report = verify_extraction(final, build, tiny_model, n_check_batches=2)
    assert report["s1_train"]["replayed_windows"] == 6 and report["s1_val"]["replayed_windows"] == 4
    for split in ("s1_train", "s1_val"):
        assert report[split]["same_device_type"] and report[split]["bitwise_equal_fraction"] == 1.0
        assert report[split]["max_error_in_fp16_ulps"] <= 0.5


def test_replay_check_detects_a_different_teacher(tiny_model, build, tmp_path):
    import copy

    final = extract_pairs(_cfg(), tiny_model, build, tmp_path / "pairs", log=lambda *a: None)
    other = copy.deepcopy(tiny_model)
    with torch.no_grad():
        w = other.transformer.h[2].mlp.c_proj.weight
        w.add_(1e-3 * torch.randn(w.shape, generator=torch.Generator().manual_seed(9)))
    with pytest.raises(AssertionError, match="not bitwise identical"):
        verify_extraction(final, build, other, n_check_batches=1)


def test_extraction_is_deterministic_D33_11(tiny_model, build, tmp_path):
    a = extract_pairs(_cfg(), tiny_model, build, tmp_path / "a", log=lambda *a: None)
    b = extract_pairs(_cfg(), tiny_model, build, tmp_path / "b", log=lambda *a: None)
    ma, mb = read_json(a / "extract.json"), read_json(b / "extract.json")
    assert ma["extract_id"] == mb["extract_id"] and ma["files"] == mb["files"]
    c = extract_pairs(_cfg(seed=1), tiny_model, build, tmp_path / "c", log=lambda *a: None)
    assert read_json(c / "extract.json")["files"]["s1_train/index.npy"] != ma["files"]["s1_train/index.npy"]


def test_batch_size_does_not_change_selection(tiny_model, build, tmp_path):
    a = extract_pairs(_cfg(batch_size=1), tiny_model, build, tmp_path / "a", log=lambda *a: None)
    b = extract_pairs(_cfg(batch_size=4), tiny_model, build, tmp_path / "b", log=lambda *a: None)
    assert np.array_equal(np.load(a / "s1_train" / "index.npy"), np.load(b / "s1_train" / "index.npy"))
    xa, _, _ = load_pairs(a, "s1_train", 2)
    xb, _, _ = load_pairs(b, "s1_train", 2)
    # different batch shapes may change fp32 rounding; stored fp16 values agree to one ulp
    diff = np.abs(np.asarray(xa, np.float32) - np.asarray(xb, np.float32))
    assert (diff <= np.spacing(np.abs(np.asarray(xa))).astype(np.float32) + 1e-7).all()


def test_position_zero_energy_matches_brute_force(tiny_model, build, tmp_path):
    final = extract_pairs(_cfg(), tiny_model, build, tmp_path / "pairs", log=lambda *a: None)
    pos0 = read_json(final / "pos0.json")
    index = np.load(final / "s1_train" / "index.npy")
    win = index[::6, 0]
    ids = torch.from_numpy(load_tokens(build, "s1_train")[win].astype(np.int64))
    got = {}
    with torch.inference_mode(), mlp_hooks(tiny_model, [0, 1, 2], lambda i, a, b: got.update({i: b.double()})):
        run_until(tiny_model, ids)
    x0 = np.load(final / "pos0_x.npy")
    y0 = np.load(final / "pos0_y.npy")
    assert x0.shape == y0.shape == (3, 32)
    for layer in range(3):
        y = got[layer]
        e = (y ** 2).sum(-1)
        share = float(e[:, 0].sum() / e.sum())
        ybar = y[:, 1:].reshape(-1, 32).mean(0)
        c = ((y - ybar) ** 2).sum(-1)
        r = pos0["splits"]["s1_train"][f"{layer:02d}"]
        assert r["energy_share_pos0"] == pytest.approx(share, rel=1e-9)
        assert r["centred_energy_share_pos0"] == pytest.approx(float(c[:, 0].sum() / c.sum()), rel=1e-9)
        assert r["pos0_input_max_dev_across_windows"] == 0.0
        assert r["pos0_output_max_dev_across_windows"] == 0.0
        np.testing.assert_allclose(y0[layer], y[0, 0].float().numpy(), rtol=0, atol=0)


def test_only_s1_pools_feed_pairs_D30(tiny_model, build, tmp_path):
    for pool in ("s2_val", "owt_test", "s2_train"):
        with pytest.raises(ValueError, match="may not feed"):
            extract_pairs(_cfg(n_windows={pool: 1}), tiny_model, build, tmp_path / pool, log=lambda *a: None)


def test_verify_detects_tampered_pairs(tiny_model, build, tmp_path):
    final = extract_pairs(_cfg(), tiny_model, build, tmp_path / "pairs", log=lambda *a: None)
    y = np.load(final / "s1_val" / "layer01.y.npy", mmap_mode="r+")
    y[0, 0] += np.float16(1.0)
    y.flush()
    del y
    with pytest.raises(AssertionError, match="hash mismatch"):
        verify_extraction(final, build)


def test_window_without_bos_is_rejected(tiny_model, build, tmp_path):
    tok = np.load(build / "s1_val" / "tokens.npy", mmap_mode="r+")
    tok[:, 0] = 7
    tok.flush()
    del tok
    with pytest.raises(RuntimeError, match="manifest"):
        extract_pairs(_cfg(), tiny_model, build, tmp_path / "pairs", log=lambda *a: None)

"""Checks on the real pinned GPT-2 small. Skipped unless the snapshot is already cached locally
(HF_HUB_CACHE, default <repo>/data/hf-hub). Never downloads. CPU is enough (a minute or two).

Inputs are synthetic sentences and synthetic packed windows: no evaluation data (D30)."""
import numpy as np
import pytest
import torch

from conftest import fake_encode, pretrained_snapshot, synthetic_corpus, write_shards

SNAP = pretrained_snapshot()
pytestmark = [pytest.mark.pretrained,
              pytest.mark.skipif(SNAP is None, reason="pinned GPT-2 snapshot not in the local HF cache")]


@pytest.fixture(scope="module")
def gpt2():
    from kmd.envinfo import configure_determinism
    from kmd.teacher import load_teacher

    configure_determinism()
    return load_teacher(SNAP)


def test_teacher_checks_on_pretrained_gpt2(gpt2):
    from kmd.checks import run_teacher_checks

    r = run_teacher_checks(gpt2, SNAP)
    assert r["structure"]["mlp_params"] == 4_722_432 and r["structure"]["n_layer"] == 12
    assert len(r["mlp_swap_D33_1"]) == 12
    assert all(v["kl"] < 1e-6 and v["max_abs_logit_diff"] == 0.0 for v in r["mlp_swap_D33_1"].values())
    assert r["reference_float64"]["max_rel_activation_err"] < 1e-4
    assert r["tokenizer"]["equal"] == 6


def test_extraction_cli_on_synthetic_windows_with_pretrained_gpt2(gpt2, tmp_path, monkeypatch):
    """End-to-end smoke of scripts/extract_activations.py on real GPT-2, without network.

    The pools are built from synthetic text with a byte-level stand-in tokenizer (token ids are
    bytes), so this exercises the CLI, hooks, storage and recomputation check, not the data."""
    import importlib.util

    from kmd.build import BuildConfig, Tokenizer, build_pools
    from kmd.envinfo import REPO_ROOT
    from kmd.owt import iter_documents
    from kmd.pools import PoolMap
    from kmd.util import read_json

    docs = synthetic_corpus(n=1500, seed=5)
    shards = write_shards(tmp_path / "corpus", docs)
    pool_map = PoolMap({"s1_train": ((0, 600),), "s1_val": ((600, 900),), "s2_train": ((900, 1000),)})
    tok = Tokenizer(lambda texts: [fake_encode(t) for t in texts], {"name": "fake-bytes/v1"})
    build = build_pools(BuildConfig(target_windows={"s1_train": 8, "s1_val": 4}, pool_map=pool_map, shards=shards),
                        iter_documents(lambda p: open(tmp_path / "corpus" / p, "rb"), shards), tok,
                        tmp_path / "owt", log=lambda *a: None)
    spec = importlib.util.spec_from_file_location("extract_cli", REPO_ROOT / "scripts" / "extract_activations.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setenv("HF_HUB_CACHE", str(SNAP.parents[2]))
    out = cli.main(["--smoke", "--offline", "--device", "cpu", "--build", str(build), "--out", str(tmp_path / "pairs"),
                    "--hf-cache", str(SNAP.parents[2]), "--layers", "0,6,11", "--batch-size", "4"])
    meta = read_json(out / "extract.json")
    assert set(meta["hook_validation"]) == {"00", "06", "11"}
    verify = read_json(out / "verify.json")
    assert verify["s1_train"]["max_error_in_fp16_ulps"] <= 1.0
    x = np.load(out / "s1_train" / "layer06.x.npy")
    assert x.shape == (8 * 64, 768) and np.isfinite(x).all()
    pos0 = read_json(out / "pos0.json")["splits"]["s1_train"]
    assert all(0.0 < v["energy_share_pos0"] < 1.0 for v in pos0.values())
    assert (out / "DISPOSABLE.txt").is_file()

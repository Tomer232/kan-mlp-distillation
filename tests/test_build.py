"""Streaming source, pool build, manifests, leakage (D33.8) and determinism (D33.11)."""
import csv

import numpy as np
import pytest

from conftest import TINY_WINDOW, fake_encode
from kmd.build import BuildConfig, build_pools, read_docs, verify_build
from kmd.owt import iter_documents
from kmd.pins import EOT_ID
from kmd.pools import DEFAULT_POOL_MAP, PoolMap
from kmd.textnorm import doc_hash, normalize
from kmd.util import read_json

# A map with large pools so the small synthetic corpus fills every requested pool.
TEST_MAP = PoolMap({"s1_train": ((0, 450),), "s1_val": ((450, 600),), "s2_val": ((600, 700),),
                    "owt_test": ((700, 750),), "s2_train": ((750, 1000),)})
TARGETS = {"s1_train": 40, "s1_val": 12, "s2_val": 6}


def _build(local_corpus, tok, out, **kw):
    cfg = BuildConfig(target_windows=kw.pop("targets", TARGETS), pool_map=kw.pop("pool_map", TEST_MAP),
                      window=TINY_WINDOW, shards=local_corpus["shards"], **kw)
    docs = iter_documents(local_corpus["opener"], local_corpus["shards"])
    return build_pools(cfg, docs, tok, out, log=lambda *a: None, encode_batch_size=16)


def test_iter_documents_order_and_provenance(local_corpus):
    got = list(iter_documents(local_corpus["opener"], local_corpus["shards"]))
    docs = local_corpus["docs"]
    n = len(local_corpus["shards"])
    expected = [d for i in range(n) for d in docs[i::n]]  # shard order, then row order
    assert [g.text for g in got] == expected
    assert [g.stream_index for g in got] == list(range(len(docs)))
    assert got[0].provenance == "shard=0,row=0" and got[1].provenance == "shard=0,row=1"


def test_rows_per_shard_spreads_the_sample(local_corpus):
    got = list(iter_documents(local_corpus["opener"], local_corpus["shards"], rows_per_shard=5))
    assert [(g.shard, g.row) for g in got] == [(s, r) for s in local_corpus["shards"] for r in range(5)]
    assert [g.stream_index for g in got] == list(range(15))


def test_build_outputs_manifests_and_verify(local_corpus, fake_tokenizer, tmp_path):
    final = _build(local_corpus, fake_tokenizer, tmp_path)
    meta = read_json(final / "build.json")
    assert final.name == f"owt-{meta['build_id']}"
    report = verify_build(final)
    assert report["leakage_check"]["unique_documents"] > 0
    for pool, n in TARGETS.items():
        tok = np.load(final / pool / "tokens.npy", mmap_mode="r")
        assert tok.shape == (n, TINY_WINDOW) and tok.dtype == np.dtype("<u2")
        assert (tok[:, 0] == EOT_ID).all()
        docs = read_docs(final / pool / "docs.tsv")
        # every stored document hashes into its own pool, and its tokens are where docs.tsv says
        texts = {doc_hash(normalize(t)): normalize(t) for t in local_corpus["docs"] if normalize(t)}
        content = tok[:, 1:].reshape(-1)
        for d in docs:
            assert TEST_MAP.pool_of_hash(d.sha256) == pool
            ids = fake_encode(texts[d.sha256])
            assert content[d.offset:d.offset + d.n_used].tolist() == ids[:d.n_used]
    assert meta["stream"]["stop_reason"] in ("all targets filled", "stream exhausted")


def test_exhausted_stream_gives_incomplete_pool_and_counts_empties(local_corpus, fake_tokenizer, tmp_path):
    final = _build(local_corpus, fake_tokenizer, tmp_path, targets={"s1_train": 10_000})
    meta = read_json(final / "build.json")
    assert meta["stream"]["stop_reason"] == "stream exhausted"
    assert meta["stream"]["streamed"] == len(local_corpus["docs"])
    assert meta["stream"]["empty_after_normalization"] == 1
    assert not meta["pools"]["s1_train"]["complete"]
    verify_build(final)


def test_literal_eot_document_is_skipped_and_recorded(local_corpus, fake_tokenizer, tmp_path):
    final = _build(local_corpus, fake_tokenizer, tmp_path)
    literal = doc_hash(normalize(local_corpus["docs"][21]))
    pool = TEST_MAP.pool_of_hash(literal)
    for name in TARGETS:
        assert literal not in {d.sha256 for d in read_docs(final / name / "docs.tsv")}
    if pool in TARGETS:
        with open(final / pool / "skipped.tsv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert any(r["sha256"] == literal and r["reason"] == "contains-eot-token" for r in rows)


def test_duplicates_land_in_one_pool_and_no_cross_pool_leakage(local_corpus, fake_tokenizer, tmp_path):
    final = _build(local_corpus, fake_tokenizer, tmp_path)
    where = {}
    for name in TARGETS:
        for d in read_docs(final / name / "docs.tsv"):
            where.setdefault(d.sha256, set()).add(name)
    assert all(len(v) == 1 for v in where.values())
    dup = doc_hash(normalize(local_corpus["docs"][4]))
    assert doc_hash(normalize(local_corpus["docs"][11])) == dup
    assert doc_hash(normalize(local_corpus["docs"][12])) == doc_hash(normalize(local_corpus["docs"][13]))


def test_build_is_deterministic(local_corpus, fake_tokenizer, tmp_path):
    a = _build(local_corpus, fake_tokenizer, tmp_path / "a")
    b = _build(local_corpus, fake_tokenizer, tmp_path / "b")
    ma, mb = read_json(a / "build.json"), read_json(b / "build.json")
    assert ma["build_id"] == mb["build_id"]
    assert {k: v["files"] for k, v in ma["pools"].items()} == {k: v["files"] for k, v in mb["pools"].items()}


def test_tokenisation_batch_size_does_not_change_output(local_corpus, fake_tokenizer, tmp_path):
    cfg = BuildConfig(target_windows=TARGETS, pool_map=TEST_MAP, window=TINY_WINDOW, shards=local_corpus["shards"])
    outs = []
    for bs in (1, 7, 1000):
        docs = iter_documents(local_corpus["opener"], local_corpus["shards"])
        outs.append(build_pools(cfg, docs, fake_tokenizer, tmp_path / str(bs), log=lambda *a: None,
                                encode_batch_size=bs))
    files = [{k: v["files"] for k, v in read_json(o / "build.json")["pools"].items()} for o in outs]
    assert files[0] == files[1] == files[2]


def test_bounded_stream_and_pool_map_in_id(local_corpus, fake_tokenizer, tmp_path):
    small = _build(local_corpus, fake_tokenizer, tmp_path / "s", max_stream_docs=50, targets={"s1_train": 10_000})
    meta = read_json(small / "build.json")
    assert meta["stream"]["streamed"] == 50 and meta["stream"]["stop_reason"] == "max_stream_docs reached"
    other = _build(local_corpus, fake_tokenizer, tmp_path / "o",
                   pool_map=PoolMap({**TEST_MAP.buckets, "s1_val": ((450, 599),), "s2_train": ((750, 1000),)}))
    assert read_json(other / "build.json")["build_id"] != read_json(_build(
        local_corpus, fake_tokenizer, tmp_path / "d") / "build.json")["build_id"]


def test_stops_early_once_targets_are_filled(local_corpus, fake_tokenizer, tmp_path):
    final = _build(local_corpus, fake_tokenizer, tmp_path, targets={"s1_train": 2})
    meta = read_json(final / "build.json")
    assert meta["stream"]["stop_reason"] == "all targets filled"
    assert meta["stream"]["streamed"] < len(local_corpus["docs"])


def test_test_pool_needs_explicit_flag(local_corpus, fake_tokenizer, tmp_path):
    with pytest.raises(ValueError, match="test pool"):
        _build(local_corpus, fake_tokenizer, tmp_path, targets={"owt_test": 1})


def test_existing_build_is_never_overwritten(local_corpus, fake_tokenizer, tmp_path):
    _build(local_corpus, fake_tokenizer, tmp_path)
    with pytest.raises(FileExistsError):
        _build(local_corpus, fake_tokenizer, tmp_path)


def test_verify_detects_tampering(local_corpus, fake_tokenizer, tmp_path):
    final = _build(local_corpus, fake_tokenizer, tmp_path)
    tok = np.load(final / "s1_val" / "tokens.npy", mmap_mode="r+")
    tok[0, 0] = 5
    tok.flush()
    del tok
    with pytest.raises(AssertionError, match="hash mismatch"):
        verify_build(final)


def test_default_map_is_used_by_default():
    assert BuildConfig(target_windows={"s1_train": 1}).pool_map is DEFAULT_POOL_MAP

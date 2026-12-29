"""Normalisation, hashing and pool assignment (D4) and the leakage checker (D33.8)."""
import hashlib

import pytest

from kmd.pools import (DEFAULT_POOL_MAP, DEFAULT_TARGET_TOKENS, EXTRACTION_POOLS, TEST_POOLS, LeakageError,
                       PoolMap, check_disjoint, parse_bucket_override)
from kmd.textnorm import bucket_of, doc_hash, normalize


def test_normalize_nfc_newlines_strip():
    assert normalize("  cafe\u0301\r\nline\rtwo \n") == "caf\u00e9\nline\ntwo"
    assert normalize(" \t\n ") == ""
    # internal whitespace is kept: only exact duplicates up to these rules collide
    assert normalize("a  b") != normalize("a b")


def test_doc_hash_is_sha256_of_utf8():
    # FIPS 180-2 test vector for SHA-256("abc")
    assert doc_hash("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    text = "東京 café"
    assert doc_hash(text) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_bucket_is_hash_mod_1000():
    h = doc_hash("abc")
    assert bucket_of(h) == int(h, 16) % 1000
    assert 0 <= bucket_of(h) < 1000


def test_whitespace_and_unicode_variants_share_a_pool():
    variants = ["caf\u00e9 au lait", "  cafe\u0301 au lait\r\n", "caf\u00e9 au lait\n\n"]
    hashes = {doc_hash(normalize(v)) for v in variants}
    assert len(hashes) == 1
    pools = {DEFAULT_POOL_MAP.pool_of_hash(h) for h in hashes}
    assert len(pools) == 1


def test_default_map_partitions_all_buckets():
    owners = [DEFAULT_POOL_MAP.pool_of_bucket(b) for b in range(1000)]
    assert None not in owners
    assert abs(sum(DEFAULT_POOL_MAP.fraction(p) for p in DEFAULT_POOL_MAP.buckets) - 1.0) < 1e-12
    # S1 is split 90/10 by document (D4)
    assert DEFAULT_POOL_MAP.fraction("s1_train") == pytest.approx(9 * DEFAULT_POOL_MAP.fraction("s1_val"))
    # week-1 defaults never build a test pool, and only S1 feeds pairs
    assert not set(DEFAULT_TARGET_TOKENS) & TEST_POOLS
    assert EXTRACTION_POOLS == {"s1_train", "s1_val"}


def test_pool_map_rejects_overlap_and_bad_ranges():
    with pytest.raises(ValueError):
        PoolMap({"a": ((0, 10),), "b": ((5, 20),)})
    with pytest.raises(ValueError):
        PoolMap({"a": ((10, 5),)})
    with pytest.raises(ValueError):
        PoolMap({"a": ((0, 1001),)})


def test_pool_map_json_round_trip_and_override():
    assert PoolMap.from_json(DEFAULT_POOL_MAP.to_json()).to_json() == DEFAULT_POOL_MAP.to_json()
    assert parse_bucket_override("s1_val=90-95,97-100") == ("s1_val", ((90, 95), (97, 100)))


def _hash_in(pool):
    i = 0
    while True:
        h = doc_hash(f"doc {i}")
        if DEFAULT_POOL_MAP.pool_of_hash(h) == pool:
            return h
        i += 1


def test_check_disjoint_passes_and_detects_leakage():
    a, b = _hash_in("s1_train"), _hash_in("s1_val")
    ok = check_disjoint({"s1_train": [a, a], "s1_val": [b]}, DEFAULT_POOL_MAP)
    assert ok["unique_documents"] == 2 and ok["documents_per_pool"] == {"s1_train": 2, "s1_val": 1}
    with pytest.raises(LeakageError, match="appears in pools"):
        check_disjoint({"s1_train": [a], "s1_val": [b, a]})
    with pytest.raises(LeakageError, match="hashes to"):
        check_disjoint({"s1_val": [a]}, DEFAULT_POOL_MAP)

"""Pool assignment by hash bucket (protocol D4) and the document-leakage check (D33.8).

Each document's bucket is SHA-256(normalised text) mod 1000 (see textnorm). A pool is a set
of half-open bucket ranges, so membership depends only on the text: duplicates always share a
pool, whatever order the stream delivers them in.

OPEN DECISION. The protocol fixes the hash rule and the approximate pool sizes, but not which
buckets belong to which pool. DEFAULT_BUCKETS below is a provisional implementation default,
not a protocol decision. It is chosen so that the week-1 pools fill at about the same streamed
rate (about 100M streamed tokens fill S1 = 10M, S2-val = 1M and OWT-test = 2M), and S1 is
split 90/10 into train and validation by document, as two separately packed pools, so no
window mixes training and validation documents. The map is recorded in every manifest and
in the build ID, and can be overridden on the command line. It should be confirmed by the
council before the pools used for experiments are built.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from .textnorm import bucket_of

MODULUS = 1000

# Provisional, see the module docstring. Ranges are half-open [lo, hi).
DEFAULT_BUCKETS: dict[str, tuple[tuple[int, int], ...]] = {
    "s1_train": ((0, 90),),
    "s1_val": ((90, 100),),
    "s2_val": ((100, 110),),
    "owt_test": ((110, 130),),
    "s2_train": ((130, 1000),),
}

# Week-1 token targets (D4). Window counts are target // 1024.
# S1 = 10M split 90/10 by document; S2-val = 1M; OWT-test = 2M (only with an explicit flag);
# S2-train is sized after the pilot (D4) and is not built by default.
DEFAULT_TARGET_TOKENS = {"s1_train": 9_000_000, "s1_val": 1_000_000, "s2_val": 1_000_000}
TEST_POOLS = frozenset({"owt_test"})
# Pools that may feed stage-1 activation pairs (D5). Everything else is refused by extract.
EXTRACTION_POOLS = frozenset({"s1_train", "s1_val"})


@dataclass(frozen=True)
class PoolMap:
    buckets: Mapping[str, tuple[tuple[int, int], ...]]

    def __post_init__(self):
        owner: dict[int, str] = {}
        for name, ranges in self.buckets.items():
            if not name.isidentifier():
                raise ValueError(f"bad pool name {name!r}")
            for lo, hi in ranges:
                if not (0 <= lo < hi <= MODULUS):
                    raise ValueError(f"bad bucket range [{lo}, {hi}) for {name}")
                for b in range(lo, hi):
                    if b in owner:
                        raise ValueError(f"bucket {b} in both {owner[b]} and {name}")
                    owner[b] = name
        object.__setattr__(self, "_owner", owner)

    def pool_of_bucket(self, bucket: int) -> str | None:
        return self._owner.get(bucket)  # type: ignore[attr-defined]

    def pool_of_hash(self, hex_digest: str) -> str | None:
        return self.pool_of_bucket(bucket_of(hex_digest, MODULUS))

    def fraction(self, name: str) -> float:
        return sum(hi - lo for lo, hi in self.buckets[name]) / MODULUS

    def to_json(self) -> dict:
        return {k: [list(r) for r in v] for k, v in sorted(self.buckets.items())}

    @classmethod
    def from_json(cls, obj: Mapping) -> "PoolMap":
        return cls({k: tuple(tuple(r) for r in v) for k, v in obj.items()})


DEFAULT_POOL_MAP = PoolMap(DEFAULT_BUCKETS)


def parse_bucket_override(text: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Parse 'name=lo-hi[,lo-hi...]' (half-open ranges)."""
    name, _, spec = text.partition("=")
    ranges = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        ranges.append((int(lo), int(hi)))
    return name.strip(), tuple(ranges)


class LeakageError(AssertionError):
    pass


def check_disjoint(pool_hashes: Mapping[str, Iterable[str]], pool_map: PoolMap | None = None) -> dict:
    """D33.8: no document hash may appear in two pools.

    If a pool map is given, also check that every hash lies in its own pool's buckets.
    Returns counts; raises LeakageError on any violation.
    """
    seen: dict[str, str] = {}
    counts = {}
    for pool, hashes in pool_hashes.items():
        n = 0
        for h in hashes:
            n += 1
            other = seen.get(h)
            if other is not None and other != pool:
                raise LeakageError(f"document {h} appears in pools {other} and {pool}")
            seen[h] = pool
            if pool_map is not None and pool_map.pool_of_hash(h) != pool:
                raise LeakageError(f"document {h} is in {pool} but hashes to "
                                   f"{pool_map.pool_of_hash(h)}")
        counts[pool] = n
    return {"documents_per_pool": counts, "unique_documents": len(seen)}

"""Build the OpenWebText pools: stream, normalise, hash, assign, tokenise, pack (D4, D6).

Output layout (one directory per build, named by its config hash):

    <out>/owt-<build_id>/
        build.json             config, pins, environment, stream statistics, file hashes
        <pool>/tokens.npy      uint16 [n_windows, 1024], position 0 = <|endoftext|>
        <pool>/docs.tsv        manifest: index, sha256, source, n_tokens, n_used, offset
        <pool>/skipped.tsv     documents of this pool that were skipped, with the reason
        <pool>/manifest.json   per-pool summary and file hashes

Only pools with a target are written. Documents that hash into a pool without a target, or
into a pool that is already full, are counted but not tokenised or stored.
"""
from __future__ import annotations

import contextlib
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from . import FORMAT_VERSION, pins
from .owt import SourceDoc
from .packing import DocRecord, WindowPacker
from .pools import DEFAULT_POOL_MAP, TEST_POOLS, PoolMap, check_disjoint
from .textnorm import NORMALIZATION_VERSION, bucket_of, doc_hash, normalize
from .util import atomic_directory, config_id, read_json, sha256_file, write_json

DOCS_HEADER = ["index", "sha256", "source", "n_tokens", "n_used", "offset"]


@dataclass
class Tokenizer:
    """Minimal tokenizer interface: batch encoding without added special tokens."""
    encode_batch: Callable[[Sequence[str]], list[list[int]]]
    identity: dict  # recorded in the build ID: name, revision, file hash


def hf_tokenizer(snapshot_dir: str | Path) -> Tokenizer:
    """The pinned GPT-2 tokenizer, loaded with the `tokenizers` library from tokenizer.json."""
    from tokenizers import Tokenizer as HFTokenizer

    path = Path(snapshot_dir) / "tokenizer.json"
    tok = HFTokenizer.from_file(str(path))
    if tok.token_to_id("<|endoftext|>") != pins.EOT_ID:
        raise RuntimeError("unexpected <|endoftext|> id")

    def encode_batch(texts: Sequence[str]) -> list[list[int]]:
        return [e.ids for e in tok.encode_batch(list(texts), add_special_tokens=False)]

    return Tokenizer(encode_batch, {"model_id": pins.MODEL_ID, "revision": pins.MODEL_REVISION,
                                    "file": "tokenizer.json", "sha256": sha256_file(path),
                                    "library": "tokenizers"})


@dataclass
class BuildConfig:
    target_windows: Mapping[str, int]
    pool_map: PoolMap = DEFAULT_POOL_MAP
    window: int = pins.WINDOW
    shards: Sequence[int] | None = None
    rows_per_shard: int | None = None   # must match the iterator passed to build_pools
    max_stream_docs: int | None = None
    allow_test_pools: bool = False
    dataset: dict = field(default_factory=lambda: {"id": pins.DATASET_ID, "revision": pins.DATASET_REVISION})

    def validate(self) -> None:
        for name, n in self.target_windows.items():
            if name not in self.pool_map.buckets:
                raise ValueError(f"unknown pool {name}")
            if n < 1:
                raise ValueError(f"pool {name} needs at least one window")
            if name in TEST_POOLS and not self.allow_test_pools:
                raise ValueError(f"{name} is a test pool (D30); pass allow_test_pools to build it")

    def id_payload(self, tokenizer_identity: dict) -> dict:
        return {
            "format": FORMAT_VERSION, "kind": "owt-pools", "dataset": dict(self.dataset),
            "shards": None if self.shards is None else list(self.shards),
            "rows_per_shard": self.rows_per_shard,
            "max_stream_docs": self.max_stream_docs, "pool_map": self.pool_map.to_json(),
            "target_windows": dict(sorted(self.target_windows.items())), "window": self.window,
            "eot": pins.EOT_ID, "normalization": NORMALIZATION_VERSION,
            "tokenizer": tokenizer_identity, "skip_policy": "empty|unicode-error|contains-eot/v1",
        }


def build_pools(cfg: BuildConfig, docs: Iterable[SourceDoc], tokenizer: Tokenizer, out_root: str | Path,
                extra_meta: dict | None = None, encode_batch_size: int = 256, log=print) -> Path:
    cfg.validate()
    payload = cfg.id_payload(tokenizer.identity)
    build_id = config_id(payload)
    final = Path(out_root) / f"owt-{build_id}"
    if final.exists():
        raise FileExistsError(f"build already exists: {final} (verify it with scripts/verify_data.py)")
    t0 = time.time()
    with atomic_directory(final) as tmp, contextlib.ExitStack() as stack:
        # the stream is closed when the build ends (stopping early leaves shards open otherwise);
        # on error every packer's partial file is closed and removed
        stack.callback(getattr(docs, "close", lambda: None))
        packers: dict[str, WindowPacker] = {}
        skipped: dict[str, list[tuple[str, str, str]]] = {}
        for name, n in cfg.target_windows.items():
            (tmp / name).mkdir()
            packers[name] = stack.enter_context(WindowPacker(tmp / name / "tokens.npy", n, cfg.window))
            skipped[name] = []
        stats = {"streamed": 0, "empty_after_normalization": 0, "unicode_error": 0,
                 "seen_per_pool": {}, "unassigned": 0, "dropped_pool_full": {},
                 "contains_eot_token": {}}
        queue: list[tuple[str, str, str, str]] = []  # pool, sha, source, text

        def drain():
            if not queue:
                return
            ids = tokenizer.encode_batch([q[3] for q in queue])
            for (pool, sha, source, _), tokens in zip(queue, ids):
                packer = packers[pool]
                if packer.full:
                    stats["dropped_pool_full"][pool] = stats["dropped_pool_full"].get(pool, 0) + 1
                elif pins.EOT_ID in tokens:
                    stats["contains_eot_token"][pool] = stats["contains_eot_token"].get(pool, 0) + 1
                    skipped[pool].append((sha, source, "contains-eot-token"))
                elif len(tokens) == 0:
                    skipped[pool].append((sha, source, "no-tokens"))
                else:
                    packer.add(sha, tokens, source)
            queue.clear()

        def all_full() -> bool:
            return all(p.full for p in packers.values())

        stop_reason = "stream exhausted"
        for doc in docs:
            if not queue and all_full():
                stop_reason = "all targets filled"
                break
            if cfg.max_stream_docs is not None and stats["streamed"] >= cfg.max_stream_docs:
                stop_reason = "max_stream_docs reached"
                break
            stats["streamed"] += 1
            text = normalize(doc.text)
            if not text:
                stats["empty_after_normalization"] += 1
                continue
            try:
                sha = doc_hash(text)
            except UnicodeEncodeError:
                stats["unicode_error"] += 1
                continue
            pool = cfg.pool_map.pool_of_hash(sha)
            if pool is None:
                stats["unassigned"] += 1
                continue
            stats["seen_per_pool"][pool] = stats["seen_per_pool"].get(pool, 0) + 1
            if pool not in packers:
                continue
            if packers[pool].full:
                stats["dropped_pool_full"][pool] = stats["dropped_pool_full"].get(pool, 0) + 1
                continue
            queue.append((pool, sha, doc.provenance, text))
            if len(queue) >= encode_batch_size:
                drain()
        drain()
        if all_full():
            stop_reason = "all targets filled"

        pool_summaries = {}
        for name, packer in packers.items():
            info = packer.finalize()
            _write_docs(tmp / name / "docs.tsv", packer.docs)
            with open(tmp / name / "skipped.tsv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, delimiter="\t", lineterminator="\n")
                w.writerow(["sha256", "source", "reason"])
                w.writerows(skipped[name])
            info.update({
                "pool": name, "buckets": [list(r) for r in cfg.pool_map.buckets[name]],
                "target_windows": cfg.target_windows[name],
                "files": {f: sha256_file(tmp / name / f) for f in ("tokens.npy", "docs.tsv", "skipped.tsv")},
            })
            write_json(tmp / name / "manifest.json", info)
            pool_summaries[name] = info
            log(f"{name}: {info['n_windows']}/{info['target_windows']} windows, "
                f"{info['n_documents']} documents{'' if info['complete'] else ' (INCOMPLETE)'}")

        leakage = check_disjoint({n: (d.sha256 for d in p.docs) for n, p in packers.items()}, cfg.pool_map)
        stats["stop_reason"] = stop_reason
        stats["seconds"] = round(time.time() - t0, 1)
        meta = {"build_id": build_id, "config": payload, "pools": pool_summaries,
                "stream": stats, "leakage_check": leakage, **(extra_meta or {})}
        write_json(tmp / "build.json", meta)
    log(f"build {build_id}: {stop_reason}; streamed {stats['streamed']} documents in {stats['seconds']} s")
    return final


def _write_docs(path: Path, docs: Sequence[DocRecord]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(DOCS_HEADER)
        for d in docs:
            w.writerow([d.index, d.sha256, d.source, d.n_tokens, d.n_used, d.offset])


def read_docs(path: str | Path) -> list[DocRecord]:
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.reader(f, delimiter="\t")
        if next(r) != DOCS_HEADER:
            raise ValueError(f"unexpected header in {path}")
        return [DocRecord(int(i), s, src, int(n), int(u), int(o)) for i, s, src, n, u, o in r]


def load_tokens(build_dir: str | Path, pool: str) -> np.ndarray:
    return np.load(Path(build_dir) / pool / "tokens.npy", mmap_mode="r")


def verify_build(build_dir: str | Path) -> dict:
    """Integrity and leakage checks on a finished build. Raises on any failure.

    - every file hash matches its manifest (D32 integrity)
    - every window starts with <|endoftext|> (D6), and token ids are < vocabulary size
    - document offsets are contiguous and match the packed token count
    - no document hash appears in two pools, and each hash lies in its pool's buckets (D33.8)
    """
    build_dir = Path(build_dir)
    meta = read_json(build_dir / "build.json")
    pool_map = PoolMap.from_json(meta["config"]["pool_map"])
    hashes = {}
    report = {}
    for name, info in meta["pools"].items():
        man = read_json(build_dir / name / "manifest.json")
        if man != info:
            raise AssertionError(f"{name}: manifest differs from build.json")
        for fname, digest in man["files"].items():
            if sha256_file(build_dir / name / fname) != digest:
                raise AssertionError(f"{name}/{fname}: hash mismatch")
        tokens = load_tokens(build_dir, name)
        if tokens.dtype != np.dtype("<u2") or tokens.shape != (man["n_windows"], man["window"]):
            raise AssertionError(f"{name}: unexpected token array {tokens.dtype} {tokens.shape}")
        if not (tokens[:, 0] == pins.EOT_ID).all():
            raise AssertionError(f"{name}: a window does not start with <|endoftext|>")
        if int(tokens.max()) >= pins.VOCAB_SIZE:
            raise AssertionError(f"{name}: token id out of range")
        docs = read_docs(build_dir / name / "docs.tsv")
        expected = 0
        for d in docs:
            if d.offset != expected:
                raise AssertionError(f"{name}: document {d.index} offset {d.offset} != {expected}")
            if bucket_of(d.sha256) not in range(1000) or pool_map.pool_of_hash(d.sha256) != name:
                raise AssertionError(f"{name}: document {d.index} hashes outside the pool")
            expected += d.n_used + (1 if d.n_used == d.n_tokens else 0)
        content = man["n_windows"] * (man["window"] - 1)
        if not (expected - 1 <= content + man["trailing_tokens_dropped"] <= expected):
            raise AssertionError(f"{name}: document lengths do not match packed tokens")
        hashes[name] = [d.sha256 for d in docs]
        report[name] = {"windows": man["n_windows"], "documents": len(docs)}
    report["leakage_check"] = check_disjoint(hashes, pool_map)
    return report

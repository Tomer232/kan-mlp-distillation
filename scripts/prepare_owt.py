"""Stream OpenWebText at the pinned revision and build the hashed, packed pools (D4, D6).

Examples (VM, from the snapshot directory; see README "Running on the VM"):

    # tiny, bounded smoke build (disposable)
    python -I -B scripts/prepare_owt.py --smoke

    # week-1 pools S1-train 9M, S1-val 1M, S2-val 1M tokens (the default targets).
    # Do not run before docs/data-addendum.md is signed off by the council.
    python -I -B scripts/prepare_owt.py

Nothing is written inside a bridge snapshot; outputs go to <workspace>/data/owt (or
<workspace>/data/smoke for --smoke).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kmd import cli, envinfo, pins  # noqa: E402
from kmd.pools import DEFAULT_BUCKETS, DEFAULT_TARGET_TOKENS, PoolMap, parse_bucket_override  # noqa: E402

SMOKE_WINDOWS = {"s1_train": 32, "s1_val": 8, "s2_val": 4}
SMOKE_MAX_DOCS = 20_000


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_common(p)
    p.add_argument("--out", type=Path, default=None, help="output root (default <workspace>/data/owt)")
    p.add_argument("--tokens", action="append", metavar="POOL=N",
                   help="token target per pool; windows = N // 1024 (default: "
                        + ", ".join(f"{k}={v}" for k, v in DEFAULT_TARGET_TOKENS.items()) + ")")
    p.add_argument("--windows", action="append", metavar="POOL=N", help="window target per pool (overrides --tokens)")
    p.add_argument("--buckets", action="append", metavar="POOL=LO-HI[,LO-HI]",
                   help="override one pool's bucket ranges (half-open, mod 1000); the default map is provisional")
    p.add_argument("--shards", default=None, help="shard indices to stream, e.g. '0-79' (default: all, in order)")
    p.add_argument("--rows-per-shard", type=int, default=None,
                   help="read only the first N rows of each shard, spreading the sample over all shards "
                        "(open choice, see docs/data-addendum.md; default: whole shards in order)")
    p.add_argument("--max-stream-docs", type=int, default=None, help="hard cap on streamed documents")
    p.add_argument("--include-test-pool", action="store_true",
                   help="allow building owt_test (a test pool, D30); never needed in week 1")
    p.add_argument("--smoke", action="store_true",
                   help=f"tiny disposable build: windows {SMOKE_WINDOWS}, at most {SMOKE_MAX_DOCS} documents")
    args = p.parse_args(argv)

    envinfo.configure_hf_env(args.hf_cache)
    from kmd.build import BuildConfig, build_pools, hf_tokenizer
    from kmd.owt import hub_opener, iter_documents, verify_hub_shards
    from kmd.teacher import snapshot_path

    if args.smoke:
        targets = dict(SMOKE_WINDOWS)
        max_docs = args.max_stream_docs or SMOKE_MAX_DOCS
        out = args.out or envinfo.DATA_DIR / "smoke" / "owt"
    else:
        tokens = cli.parse_assignments(args.tokens) or dict(DEFAULT_TARGET_TOKENS)
        targets = {k: v // pins.WINDOW for k, v in tokens.items()}
        targets.update(cli.parse_assignments(args.windows))
        max_docs = args.max_stream_docs
        out = args.out or envinfo.DATA_DIR / "owt"
    cli.guard_snapshot_writes(out)
    buckets = dict(DEFAULT_BUCKETS)
    for item in args.buckets or []:
        name, ranges = parse_bucket_override(item)
        buckets[name] = ranges
    pool_map = PoolMap(buckets)
    shards = cli.parse_ranges(args.shards) if args.shards else None

    cfg = BuildConfig(target_windows=targets, pool_map=pool_map, shards=shards, rows_per_shard=args.rows_per_shard,
                      max_stream_docs=max_docs, allow_test_pools=args.include_test_pool)
    cfg.validate()
    cli.say(f"targets (windows): {targets}; pool map: {pool_map.to_json()}")
    if not args.smoke:
        cli.say("NOTE: the bucket map, normalisation and packing are provisional until the council signs "
                "docs/data-addendum.md. Do not publish manifests from this build before then.")
    snap = snapshot_path(offline=args.offline)
    tok = hf_tokenizer(snap)
    cli.say("checking the pinned shard list on the Hub")
    verify_hub_shards()
    docs = iter_documents(hub_opener(), shards, rows_per_shard=args.rows_per_shard)
    meta = {"purpose": "smoke test, disposable; never use for experiments" if args.smoke
            else "week-1 pools, provisional until docs/data-addendum.md is signed off",
            "disposable": bool(args.smoke), "environment": envinfo.environment(), "code": envinfo.code_revision(),
            "argv": sys.argv[1:] if argv is None else list(argv)}
    final = build_pools(cfg, docs, tok, out, extra_meta=meta, log=cli.say)
    if args.smoke:
        (final / "DISPOSABLE.txt").write_text("Smoke-test output. Disposable. Never use for experiments.\n",
                                              encoding="utf-8")
    cli.say(f"written: {final}")
    return final


if __name__ == "__main__":
    main()

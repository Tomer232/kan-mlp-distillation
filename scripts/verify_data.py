"""Verify a pool build and, optionally, an activation extraction made from it.

    python -I -B scripts/verify_data.py --build <dir> [--pairs <dir>] [--recompute-batches 1]

Build checks: file hashes, <|endoftext|> at position 0 of every window, token ids in range,
contiguous document offsets, and D33.8 (no document hash in two pools; every hash inside its
pool's buckets). Pair checks: file hashes, index validity (no position 0), token files
unchanged, and with --recompute-batches > 0 a replay of the first extraction batches with the
teacher (bitwise on the extraction's device type, at most 1 fp16 ulp elsewhere).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kmd import cli, envinfo  # noqa: E402


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_common(p)
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--pairs", type=Path, default=None)
    p.add_argument("--recompute-batches", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    envinfo.configure_determinism()
    envinfo.configure_hf_env(args.hf_cache)
    from kmd.build import verify_build
    from kmd.extract import verify_extraction

    report = {"build": verify_build(args.build)}
    if args.pairs:
        model, device = None, args.device or cli.default_device()
        if args.recompute_batches > 0:
            from kmd.teacher import load_teacher, snapshot_path
            model = load_teacher(snapshot_path(offline=args.offline), device=device)
        report["pairs"] = verify_extraction(args.pairs, args.build, model, args.recompute_batches, device)
    print(json.dumps(report, indent=2))
    print("PASS")
    return report


if __name__ == "__main__":
    main()

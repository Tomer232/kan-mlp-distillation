"""Extract GPT-2 MLP activation pairs from the S1 pools of a build (D2, D5, D6).

Examples (VM):

    # tiny disposable smoke extraction from a smoke build
    python -I -B scripts/extract_activations.py --smoke --build <workspace>/data/smoke/owt/owt-<id>

    # D5 default: 64 positions per window, 7031 + 781 windows, all 12 layers
    # (449,984 + 49,984 = 499,968 pairs per layer, about 18.4 GB in fp16).
    python -I -B scripts/extract_activations.py --build <workspace>/data/owt/owt-<id>

    # D5 sensitivity check, block 0 only: dense extraction of about 490 windows
    python -I -B scripts/extract_activations.py --build ... --dense --layers 0 \
        --train-windows 440 --val-windows 49

Only S1-train and S1-val can be used (D5, D30). The teacher runs in fp32 with deterministic
kernels and TF32 off; pairs are stored in fp16. After writing, the first extraction batch of
each split is replayed with the same batch shape and must match the stored values bitwise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kmd import cli, envinfo, pins  # noqa: E402

DEFAULT_TRAIN_WINDOWS = 7031   # x 64 = 449,984 pairs
DEFAULT_VAL_WINDOWS = 781      # x 64 =  49,984 pairs; total <= 500,000 (proposal, D5)
SMOKE = {"train": 8, "val": 4}


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_common(p)
    p.add_argument("--build", type=Path, required=True, help="a finished build directory (owt-<id>)")
    p.add_argument("--out", type=Path, default=None, help="output root (default <workspace>/data/pairs)")
    p.add_argument("--layers", default=f"0-{pins.N_LAYER - 1}")
    p.add_argument("--train-windows", type=int, default=DEFAULT_TRAIN_WINDOWS)
    p.add_argument("--val-windows", type=int, default=DEFAULT_VAL_WINDOWS)
    p.add_argument("--positions", type=int, default=pins.POSITIONS_PER_WINDOW)
    p.add_argument("--dense", action="store_true", help="all positions 1..1023 (D5 sensitivity check)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--recompute-batches", type=int, default=1,
                   help="extraction batches per split to replay after writing (bitwise check)")
    p.add_argument("--smoke", action="store_true", help=f"tiny disposable extraction: windows {SMOKE}")
    args = p.parse_args(argv)

    envinfo.configure_determinism()
    envinfo.configure_hf_env(args.hf_cache)
    from kmd.build import verify_build
    from kmd.extract import ExtractConfig, extract_pairs, verify_extraction
    from kmd.teacher import check_teacher_structure, load_teacher, snapshot_path
    from kmd.util import read_json, write_json

    build_meta = read_json(args.build / "build.json")
    if args.smoke:
        n_train, n_val = SMOKE["train"], SMOKE["val"]
        out = args.out or envinfo.DATA_DIR / "smoke" / "pairs"
    else:
        if build_meta.get("disposable"):
            sys.exit("this build is a disposable smoke build; use --smoke or a real build")
        n_train, n_val = args.train_windows, args.val_windows
        out = args.out or envinfo.DATA_DIR / "pairs"
    cli.guard_snapshot_writes(out)
    device = args.device or cli.default_device()
    if (n_train + n_val) * (1023 if args.dense else args.positions) > 2 * pins.MAX_PAIRS_PER_LAYER:
        cli.say("WARNING: more pairs than the D5 budget")

    cli.say("verifying the build (hashes, BOS at position 0, document leakage)")
    cli.say(verify_build(args.build))
    model = load_teacher(snapshot_path(offline=args.offline), device=device)
    check_teacher_structure(model)
    cfg = ExtractConfig(layers=cli.parse_ranges(args.layers), n_windows={"s1_train": n_train, "s1_val": n_val},
                        positions_per_window=args.positions, dense=args.dense, seed=args.seed,
                        batch_size=args.batch_size, device=device)
    meta = {"purpose": "smoke test, disposable; never use for experiments" if args.smoke else "stage-1 pairs",
            "disposable": bool(args.smoke or build_meta.get("disposable")),
            "environment": envinfo.environment(), "code": envinfo.code_revision(),
            "argv": sys.argv[1:] if argv is None else list(argv)}
    final = extract_pairs(cfg, model, args.build, out, extra_meta=meta, log=cli.say)
    report = verify_extraction(final, args.build, model, args.recompute_batches, device)
    write_json(final / "verify.json", report)
    if meta["disposable"]:
        (final / "DISPOSABLE.txt").write_text("Smoke-test output. Disposable. Never use for experiments.\n",
                                              encoding="utf-8")
    pos0 = read_json(final / "pos0.json")
    for split, layers in pos0["splits"].items():
        shares = ", ".join(f"{l}: {v['energy_share_pos0']:.3f}" for l, v in layers.items())
        cli.say(f"{split} position-0 energy share by layer: {shares}")
    cli.say(f"recomputation check: {report}")
    cli.say(f"written: {final}")
    return final


if __name__ == "__main__":
    main()

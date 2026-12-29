"""Check the pinned pretrained GPT-2 teacher and tokenizer. No data, no training.

Runs, on short synthetic sentences only:
  - structure: frozen, eval mode, eager attention, 12 MLPs of 4,722,432 parameters (D1, D3)
  - tokenizer: the `tokenizers` GPT-2 tokenizer equals an independent reference BPE
  - hook validation on all 12 layers: the hook pair is (ln_2 output, MLP output before the
    residual addition) (D2)
  - D33.1: swapping in a copy of each original MLP gives identical logits and zero MSE
  - an independent NumPy float64 GPT-2 forward pass agrees with the fp32 teacher on logits and
    on every layer's activation pair
  - a cross-implementation anchor (see kmd.checks.ANCHOR) is reproduced by both
  - two forward passes are bitwise identical (D33.11)

    python -I -B scripts/check_teacher.py [--device cuda] [--report <path.json>]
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
    p.add_argument("--device", default=None)
    p.add_argument("--report", type=Path, default=None, help="write the JSON report here")
    args = p.parse_args(argv)

    envinfo.configure_determinism()
    envinfo.configure_hf_env(args.hf_cache)
    from kmd.checks import run_teacher_checks
    from kmd.teacher import load_teacher, snapshot_path
    from kmd.util import write_json

    device = args.device or cli.default_device()
    snap = snapshot_path(offline=args.offline)
    model = load_teacher(snap, device=device)
    report = run_teacher_checks(model, snap)
    report["environment"] = envinfo.environment()
    report["code"] = envinfo.code_revision()
    summary = {
        "max_abs_logit_err_vs_float64": report["reference_float64"]["max_abs_logit_err"],
        "max_rel_activation_err_vs_float64": report["reference_float64"]["max_rel_activation_err"],
        "anchor_nll_hf_minus_anchor": report["anchor"]["nll_hf_minus_anchor"],
        "swap_max_kl": max(v["kl"] for v in report["mlp_swap_D33_1"].values()),
        "tokenizer_equal_texts": report["tokenizer"]["equal"],
    }
    cli.say(json.dumps(summary, indent=2))
    if args.report:
        cli.guard_snapshot_writes(args.report)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, report)
        cli.say(f"report: {args.report}")
    cli.say("PASS")
    return report


if __name__ == "__main__":
    main()

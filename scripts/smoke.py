"""Tiny, bounded end-to-end smoke run for the VM. All outputs are disposable.

Steps:
  1. environment versus requirements.txt: any mismatch stops the smoke run (no override)
  2. pretrained teacher checks (scripts/check_teacher.py)
  3. a smoke pool build from real streamed OpenWebText (at most 20,000 documents; a few hundred
     are usually enough), done twice into separate directories; the file hashes must match (D33.11)
  4. a smoke extraction (8 + 4 windows, all 12 layers), done twice; the data file hashes must match
  5. verification of build and pairs, including a bitwise replay of the first extraction batch

    python -I -B scripts/smoke.py [--device cuda] [--summary <workspace>/outbox/smoke.json]

Outputs go to <workspace>/data/smoke/run-<UTC time>/ and are marked DISPOSABLE.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from kmd import cli, envinfo  # noqa: E402


def _script(name):
    spec = importlib.util.spec_from_file_location(f"kmd_script_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_common(p)
    p.add_argument("--device", default=None)
    p.add_argument("--summary", type=Path, default=None, help="also write the summary JSON here")
    args = p.parse_args(argv)
    common = (["--hf-cache", args.hf_cache] if args.hf_cache else []) + (["--offline"] if args.offline else [])
    device = ["--device", args.device] if args.device else []
    root = envinfo.DATA_DIR / "smoke" / datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    cli.guard_snapshot_writes(root)
    from kmd.util import read_json, write_json

    summary = {"disposable": True, "root": str(root)}
    cli.say("== 1. environment")
    if _script("check_env").main([]) != 0:
        raise SystemExit("SMOKE FAILED: the environment does not match requirements.txt (see above)")
    summary["environment_matches_lock"] = True
    cli.say("== 2. pretrained teacher checks")
    teacher = _script("check_teacher").main(common + device + ["--report", str(root / "check_teacher.json")])
    summary["teacher"] = {"max_abs_logit_err_vs_float64": teacher["reference_float64"]["max_abs_logit_err"],
                          "anchor_nll_hf_minus_anchor": teacher["anchor"]["nll_hf_minus_anchor"]}
    cli.say("== 3. smoke pool build, twice")
    prep = _script("prepare_owt")
    b1 = prep.main(common + ["--smoke", "--out", str(root / "owt")])
    b2 = prep.main(common + ["--smoke", "--out", str(root / "owt-repeat")])
    m1, m2 = read_json(b1 / "build.json"), read_json(b2 / "build.json")
    files1 = {k: v["files"] for k, v in m1["pools"].items()}
    files2 = {k: v["files"] for k, v in m2["pools"].items()}
    if files1 != files2:
        raise AssertionError("repeated smoke builds differ (D33.11)")
    summary["build"] = {"id": m1["build_id"], "pools": {k: v["n_windows"] for k, v in m1["pools"].items()},
                        "stream": m1["stream"], "repeat_identical": True}
    cli.say("== 4. smoke extraction, twice")
    ext = _script("extract_activations")
    e1 = ext.main(common + device + ["--smoke", "--build", str(b1), "--out", str(root / "pairs")])
    e2 = ext.main(common + device + ["--smoke", "--build", str(b1), "--out", str(root / "pairs-repeat")])
    x1, x2 = read_json(e1 / "extract.json"), read_json(e2 / "extract.json")
    if x1["files"] != x2["files"]:
        raise AssertionError("repeated smoke extractions differ (D33.11)")
    summary["pairs"] = {"id": x1["extract_id"], "repeat_identical": True,
                        "hook_validation_layers": len(x1["hook_validation"]),
                        "verify": read_json(e1 / "verify.json"),
                        "pos0": read_json(e1 / "pos0.json")["splits"]}
    cli.say("== 5. verification")
    _script("verify_data").main(common + device + ["--build", str(b1), "--pairs", str(e1), "--recompute-batches", "1"])
    summary["environment"] = envinfo.environment()
    summary["code"] = envinfo.code_revision()
    write_json(root / "smoke-summary.json", summary)
    if args.summary:
        cli.guard_snapshot_writes(args.summary)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.summary, summary)
    cli.say(json.dumps({k: summary[k] for k in ("build", "teacher")}, indent=2))
    cli.say(f"SMOKE PASS. Disposable outputs in {root}")
    return summary


if __name__ == "__main__":
    main()

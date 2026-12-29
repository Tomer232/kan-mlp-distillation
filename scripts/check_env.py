"""Compare the installed packages with requirements.txt and print the environment.

    python -I -B scripts/check_env.py            # exit 1 on any mismatch
    python -I -B scripts/check_env.py --warn-only

Only lines whose markers apply to this platform are compared, plus the Python minor version
(3.12). It also reports whether CUDA and native bf16 are available. No network access.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kmd import envinfo  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--warn-only", action="store_true")
    args = p.parse_args(argv)
    pins = envinfo.parse_requirements()
    diff = envinfo.compare_installed(pins)
    if sys.version_info[:2] != (3, 12):
        diff["python"] = ("3.12.x", sys.version.split()[0])
    print(json.dumps({"environment": envinfo.environment(), "code": envinfo.code_revision(),
                      "pinned_packages_checked": len(pins)}, indent=2))
    if diff:
        print("MISMATCH (package: pinned -> installed):")
        for name, (want, have) in sorted(diff.items()):
            print(f"  {name}: {want} -> {have}")
        return 0 if args.warn_only else 1
    print(f"OK: all {len(pins)} pinned packages for this platform match requirements.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())

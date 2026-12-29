"""Shared command-line helpers for the scripts/ entry points."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .envinfo import REPO_ROOT, WORKSPACE


def parse_ranges(text: str) -> list[int]:
    """'0-11' or '0,6,11' or '0-2,9-11' -> sorted unique ints (ranges inclusive)."""
    out = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        elif part:
            out.add(int(part))
    return sorted(out)


def parse_assignments(items: list[str] | None) -> dict[str, int]:
    out = {}
    for item in items or []:
        name, _, value = item.partition("=")
        if not value:
            raise argparse.ArgumentTypeError(f"expected name=value, got {item!r}")
        out[name.strip()] = int(value.replace("_", ""))
    return out


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hf-cache", default=None,
                        help="Hugging Face hub cache (default: $HF_HUB_CACHE, else <workspace>/data/hf-hub)")
    parser.add_argument("--offline", action="store_true",
                        help="use only cached model files (no Hub requests for the model)")


def say(*args) -> None:
    print(*args, flush=True)


def guard_snapshot_writes(path: Path) -> None:
    """Refuse to write outputs inside a bridge snapshot (source/<commit>), which must stay unchanged."""
    path = path.resolve()
    if REPO_ROOT.parent.name == "source" and (path == REPO_ROOT or REPO_ROOT in path.parents):
        sys.exit(f"refusing to write inside the read-only snapshot {REPO_ROOT}; choose another --out")

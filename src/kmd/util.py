"""Small helpers: hashing, canonical JSON, IDs and atomic output directories."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterator


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    """Deterministic JSON used for IDs: sorted keys, no whitespace, ASCII only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_id(obj: Any, length: int = 16) -> str:
    return sha256_bytes(canonical_json(obj).encode("ascii"))[:length]


def write_json(path: str | os.PathLike, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")


def read_json(path: str | os.PathLike) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stable_seed(*parts: Any) -> int:
    """A 64-bit seed derived from named parts, for independent named RNG streams."""
    digest = hashlib.sha256(canonical_json(list(parts)).encode("ascii")).digest()
    return int.from_bytes(digest[:8], "little")


def hash_tree(folder: str | os.PathLike, exclude: tuple[str, ...] = ()) -> dict[str, str]:
    """SHA-256 of every regular file below folder, keyed by POSIX relative path."""
    root = Path(folder)
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in exclude:
            out[rel] = sha256_file(p)
    return out


@contextlib.contextmanager
def atomic_directory(final: str | os.PathLike) -> Iterator[Path]:
    """Yield a temporary sibling directory and rename it to `final` on success.

    An existing `final` is never overwritten. On failure the partial directory is kept,
    renamed with a `failed-` prefix, so the cause can be inspected (D31: no silent reruns).
    """
    final = Path(final)
    if final.exists():
        raise FileExistsError(f"refusing to overwrite {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f"partial-{final.name}-{uuid.uuid4().hex[:8]}")
    tmp.mkdir()
    try:
        yield tmp
    except BaseException:
        failed = final.with_name(f"failed-{final.name}-{uuid.uuid4().hex[:8]}")
        with contextlib.suppress(OSError):
            tmp.rename(failed)
        raise
    tmp.rename(final)


def remove_tree(path: str | os.PathLike) -> None:
    shutil.rmtree(path)

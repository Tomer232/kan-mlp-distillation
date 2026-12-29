"""Pool-specific packing into 1024-token windows that start with <|endoftext|> (D4, D6).

Layout. Each pool has its own content stream:

    doc_1 tokens, EOT, doc_2 tokens, EOT, doc_3 tokens, EOT, ...

Window w is [EOT] + content[w*1023 : (w+1)*1023]. Position 0 is therefore always EOT (D6),
documents inside a window are separated by EOT, and a document may continue into the next
window. Documents are packed in stream order. The packer stops after exactly `n_windows`
windows; the tail of the last document that does not fit is dropped and recorded.

Windows are written as rows of a little-endian uint16 array (token ids < 65536) and
finalised as a .npy file that np.load(..., mmap_mode="r") can map.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .pins import EOT_ID, WINDOW


@dataclass
class DocRecord:
    index: int          # order within the pool
    sha256: str
    source: str         # provenance, e.g. "shard=3,row=1290"
    n_tokens: int       # tokens of the document (without the EOT separator)
    n_used: int         # tokens actually packed (< n_tokens only for the last document)
    offset: int         # index of the first token in the pool's content stream


@dataclass
class WindowPacker:
    path: Path
    n_windows: int
    window: int = WINDOW
    eot: int = EOT_ID
    docs: list[DocRecord] = field(default_factory=list)

    def __post_init__(self):
        if self.window < 2 or self.n_windows < 1:
            raise ValueError("need window >= 2 and n_windows >= 1")
        if not 0 <= self.eot < 2**16:
            raise ValueError("EOT id must fit uint16")
        self.path = Path(self.path)
        self.content_per_window = self.window - 1
        self.capacity = self.n_windows * self.content_per_window
        self.filled = 0
        self.rows_written = 0
        self._row = np.empty(self.window, dtype="<u2")
        self._row[0] = self.eot
        self._n = 0  # content tokens currently in self._row[1:]
        self._raw = self.path.with_suffix(".raw")
        self._fh = open(self._raw, "wb")

    def __enter__(self) -> "WindowPacker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()

    def abort(self) -> None:
        """Close and delete the partial output (used on errors)."""
        if not self._fh.closed:
            self._fh.close()
        if self._raw.exists():
            os.remove(self._raw)

    @property
    def full(self) -> bool:
        return self.filled >= self.capacity

    def add(self, sha256: str, tokens: Sequence[int], source: str) -> int:
        """Append one document and its EOT separator. Returns the number of tokens used."""
        if self.full:
            raise RuntimeError("packer is full")
        if len(tokens) == 0:
            raise ValueError("empty document")
        arr = np.asarray(tokens, dtype=np.int64)
        if arr.min() < 0 or arr.max() >= 2**16:
            raise ValueError("token id does not fit uint16")
        if (arr == self.eot).any():
            raise ValueError("document contains the EOT id; it must be filtered before packing")
        room = self.capacity - self.filled
        seq = np.empty(len(arr) + 1, dtype="<u2")
        seq[:-1] = arr
        seq[-1] = self.eot
        used = min(len(seq), room)
        self.docs.append(DocRecord(len(self.docs), sha256, source, len(arr),
                                   min(len(arr), used), self.filled))
        self._write(seq[:used])
        self.filled += used
        return used

    def _write(self, seq: np.ndarray) -> None:
        c = self.content_per_window
        i = 0
        while i < len(seq):
            take = min(c - self._n, len(seq) - i)
            self._row[1 + self._n:1 + self._n + take] = seq[i:i + take]
            self._n += take
            i += take
            if self._n == c:
                self._fh.write(self._row.tobytes())
                self.rows_written += 1
                self._n = 0

    def finalize(self) -> dict:
        """Write the .npy file. Only complete windows are kept."""
        if self._fh.closed:
            raise RuntimeError("packer already finalised or aborted")
        self._fh.close()
        n = self.rows_written
        dropped_partial = self._n
        if n == 0:
            os.remove(self._raw)
            raise RuntimeError(f"no complete window for {self.path}")
        raw = np.memmap(self._raw, dtype="<u2", mode="r", shape=(n, self.window))
        out = np.lib.format.open_memmap(self.path, mode="w+", dtype="<u2", shape=(n, self.window))
        step = 4096
        for i in range(0, n, step):
            out[i:i + step] = raw[i:i + step]
        out.flush()
        del out, raw
        os.remove(self._raw)
        return {"n_windows": n, "window": self.window, "content_tokens": n * self.content_per_window,
                "trailing_tokens_dropped": dropped_partial, "n_documents": len(self.docs),
                "complete": n == self.n_windows}


def locate(offset: int, window: int = WINDOW) -> tuple[int, int]:
    """Map a content-stream offset to (window index, position). Positions are >= 1."""
    w, r = divmod(offset, window - 1)
    return w, r + 1


def window_documents(docs: Sequence[DocRecord], window_index: int, window: int = WINDOW) -> list[int]:
    """Indices of documents with at least one token in the given window."""
    c = window - 1
    lo, hi = window_index * c, (window_index + 1) * c
    return [d.index for d in docs if d.offset < hi and d.offset + d.n_used > lo]

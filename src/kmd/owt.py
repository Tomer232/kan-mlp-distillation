"""Bounded streaming of the pinned OpenWebText Parquet shards (D4).

Documents are read shard by shard, row group by row group, through range requests, so only
the part of the corpus that is consumed is downloaded. Order is deterministic: shard order as
given (default 0..79), then row order. Each document carries its provenance (shard, row), so
a manifest can be traced back to the exact source rows of the pinned revision.

The opener is injectable so tests can run on local Parquet files without network access.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO, Callable, Iterator, Sequence

from . import pins

Opener = Callable[[str], BinaryIO]


@dataclass(frozen=True)
class SourceDoc:
    stream_index: int   # position in the overall stream, from 0
    shard: int
    row: int
    text: str

    @property
    def provenance(self) -> str:
        return f"shard={self.shard},row={self.row}"


def hub_opener(repo_id: str = pins.DATASET_ID, revision: str = pins.DATASET_REVISION,
               block_size: int = 8 << 20) -> Opener:
    """Open files of a Hub dataset repository at a fixed revision, anonymously."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=False)

    def open_file(path: str) -> BinaryIO:
        return fs.open(f"datasets/{repo_id}@{revision}/{path}", "rb", block_size=block_size)

    return open_file


def verify_hub_shards(repo_id: str = pins.DATASET_ID, revision: str = pins.DATASET_REVISION) -> list[str]:
    """Check that the pinned revision lists exactly the expected shard files."""
    from huggingface_hub import HfApi

    info = HfApi(token=False).dataset_info(repo_id, revision=revision)
    if info.sha != revision:
        raise RuntimeError(f"Hub returned revision {info.sha}, expected {revision}")
    found = sorted(s.rfilename for s in info.siblings
                   if s.rfilename.startswith("plain_text/train-") and s.rfilename.endswith(".parquet"))
    expected = [pins.dataset_shard_name(i) for i in range(pins.DATASET_N_SHARDS)]
    if found != expected:
        raise RuntimeError("unexpected OpenWebText shard list at the pinned revision")
    return found


def iter_documents(opener: Opener, shards: Sequence[int] | None = None,
                   shard_name: Callable[[int], str] = pins.dataset_shard_name,
                   column: str = pins.DATASET_TEXT_COLUMN, batch_rows: int = 512,
                   rows_per_shard: int | None = None) -> Iterator[SourceDoc]:
    """Yield documents shard by shard. With rows_per_shard, only the first that many rows of
    each shard are read, which spreads a bounded sample over all shards instead of taking a
    prefix of the first shard (an open choice, see docs/data-addendum.md)."""
    import pyarrow.parquet as pq

    shards = list(range(pins.DATASET_N_SHARDS)) if shards is None else list(shards)
    stream_index = 0
    for shard in shards:
        with opener(shard_name(shard)) as fh:
            pf = pq.ParquetFile(fh)
            row = 0
            for batch in pf.iter_batches(batch_size=batch_rows, columns=[column]):
                for text in batch.column(0).to_pylist():
                    if rows_per_shard is not None and row >= rows_per_shard:
                        break
                    if text is None:
                        text = ""
                    yield SourceDoc(stream_index, shard, row, text)
                    stream_index += 1
                    row += 1
                if rows_per_shard is not None and row >= rows_per_shard:
                    break

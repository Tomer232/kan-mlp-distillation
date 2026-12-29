"""Packing into windows with <|endoftext|> at position 0 (D6), stored as uint16."""
import numpy as np
import pytest

from kmd.packing import WindowPacker, locate, window_documents
from kmd.pins import EOT_ID

W = 8  # window length; 7 content tokens per window


def _pack(tmp_path, docs, n_windows):
    with WindowPacker(tmp_path / "tokens.npy", n_windows, W) as p:
        for i, d in enumerate(docs):
            if p.full:
                break
            p.add(f"h{i}", d, f"row={i}")
        info = p.finalize()
    return p, info, np.load(tmp_path / "tokens.npy", mmap_mode="r")


def test_layout_and_content_stream(tmp_path):
    docs = [[1, 2, 3], [4, 5, 6, 7, 8, 9], [10], [11, 12, 13, 14, 15]]
    p, info, tok = _pack(tmp_path, docs, n_windows=2)
    assert tok.dtype == np.dtype("<u2") and tok.shape == (2, W)
    assert (tok[:, 0] == EOT_ID).all()
    stream = [t for d in docs for t in d + [EOT_ID]]
    assert tok[:, 1:].reshape(-1).tolist() == stream[:14]
    assert info["complete"] and info["n_windows"] == 2
    # third and fourth documents: the fourth is cut at the capacity
    assert [d.offset for d in p.docs] == [0, 4, 11, 13]
    assert p.docs[3].n_tokens == 5 and p.docs[3].n_used == 1
    assert locate(4, W) == (0, 5) and locate(7, W) == (1, 1)
    assert window_documents(p.docs, 0, W) == [0, 1] and window_documents(p.docs, 1, W) == [1, 2, 3]


def test_incomplete_stream_keeps_only_complete_windows(tmp_path):
    p, info, tok = _pack(tmp_path, [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]], n_windows=5)
    assert tok.shape == (1, W) and not info["complete"]
    assert info["trailing_tokens_dropped"] == 4  # 11 tokens with EOT, 7 in the first window


def test_rejects_eot_inside_document_and_out_of_range(tmp_path):
    with WindowPacker(tmp_path / "t.npy", 1, W) as p:
        with pytest.raises(ValueError, match="EOT"):
            p.add("h", [1, EOT_ID, 2], "x")
        with pytest.raises(ValueError, match="uint16"):
            p.add("h", [70000], "x")
        with pytest.raises(ValueError, match="empty"):
            p.add("h", [], "x")
        p.abort()
    assert not (tmp_path / "t.raw").exists()


def test_error_inside_context_removes_partial_file(tmp_path):
    with pytest.raises(RuntimeError, match="boom"):
        with WindowPacker(tmp_path / "t.npy", 2, W) as p:
            p.add("h", [1, 2, 3], "x")
            raise RuntimeError("boom")
    assert p._fh.closed and not (tmp_path / "t.raw").exists()


def test_packing_is_deterministic(tmp_path):
    rng = np.random.default_rng(0)
    docs = [rng.integers(0, 50000, rng.integers(1, 30)).tolist() for _ in range(40)]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    _, _, t1 = _pack(tmp_path / "a", docs, 20)
    _, _, t2 = _pack(tmp_path / "b", docs, 20)
    assert np.array_equal(t1, t2)

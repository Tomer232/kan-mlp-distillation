"""Shared fixtures. Everything here is offline: synthetic text, local Parquet files and a tiny
randomly initialised GPT-2. The pretrained tests in test_pretrained.py are skipped unless the
pinned snapshot is already in the local Hugging Face cache."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"  # tests never touch the network
from kmd import pins  # noqa: E402
from kmd.envinfo import DATA_DIR  # noqa: E402

os.environ.setdefault("HF_HUB_CACHE", str(DATA_DIR / "hf-hub"))

from kmd.build import Tokenizer  # noqa: E402

TINY_WINDOW = 32


def fake_encode(text: str) -> list[int]:
    """Byte-level stand-in for the GPT-2 tokenizer: UTF-8 bytes as ids (all < 256).

    Like the real `tokenizers` GPT-2 tokenizer, it turns a literal "<|endoftext|>" into the
    special id, so the pipeline's skip rule is exercised.
    """
    ids: list[int] = []
    for j, part in enumerate(text.split("<|endoftext|>")):
        if j:
            ids.append(pins.EOT_ID)
        ids.extend(part.encode("utf-8"))
    return ids


@pytest.fixture
def fake_tokenizer() -> Tokenizer:
    return Tokenizer(lambda texts: [fake_encode(t) for t in texts], {"name": "fake-bytes/v1"})


def synthetic_corpus(n: int = 400, seed: int = 0) -> list[str]:
    """Deterministic synthetic documents, with duplicates, whitespace variants and empties."""
    import random

    rng = random.Random(seed)
    words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
             "sigma tau upsilon phi chi psi omega café naïve 東京").split()
    docs = []
    for i in range(n):
        body = " ".join(rng.choice(words) for _ in range(rng.randint(3, 40)))
        docs.append(f"Document {i}. {body}")
    docs[10] = docs[3]                                 # exact duplicate
    docs[11] = "  " + docs[4] + "\r\n"                # duplicate after normalisation
    docs[12] = "cafe\u0301 " + docs[5]                 # decomposed é ...
    docs[13] = "caf\u00e9 " + docs[5]                  # ... and composed é: same after NFC
    docs[20] = "   \n\t "                              # empty after normalisation
    docs[21] = "Text with a literal <|endoftext|> inside."
    return docs


def write_shards(folder: Path, docs: list[str], n_shards: int = 3) -> list[int]:
    """Write docs round-robin into Parquet files named like the real OpenWebText shards."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    (folder / "plain_text").mkdir(parents=True, exist_ok=True)
    per = [docs[i::n_shards] for i in range(n_shards)]
    for i, texts in enumerate(per):
        pq.write_table(pa.table({"text": texts}), folder / pins.dataset_shard_name(i), row_group_size=17)
    return list(range(n_shards))


@pytest.fixture
def local_corpus(tmp_path):
    docs = synthetic_corpus()
    folder = tmp_path / "corpus"
    shards = write_shards(folder, docs)

    def opener(path):
        return open(folder / path, "rb")

    return {"docs": docs, "shards": shards, "opener": opener, "folder": folder}


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """A randomly initialised GPT-2 (3 layers, width 32) saved as safetensors."""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(1234)
    cfg = GPT2Config(vocab_size=pins.VOCAB_SIZE, n_positions=64, n_embd=32, n_layer=3, n_head=4,
                     bos_token_id=pins.EOT_ID, eos_token_id=pins.EOT_ID)
    model = GPT2LMHeadModel(cfg)
    # make attention, MLP outputs and the (tied) output distribution non-trivial: larger random
    # weights than the default init, which would give almost uniform next-token distributions
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0, 1.0 if p.shape[0] == pins.VOCAB_SIZE else 0.2)
    path = tmp_path_factory.mktemp("tiny-gpt2")
    model.save_pretrained(path, safe_serialization=True)
    return path


@pytest.fixture(scope="session")
def tiny_model(tiny_model_dir):
    from kmd.envinfo import configure_determinism
    from kmd.teacher import load_teacher

    configure_determinism()
    return load_teacher(tiny_model_dir)


def pretrained_snapshot() -> Path | None:
    """The pinned GPT-2 snapshot if it is already cached locally, else None."""
    cache = Path(os.environ.get("HF_HUB_CACHE", DATA_DIR / "hf-hub"))
    snap = cache / "models--openai-community--gpt2" / "snapshots" / pins.MODEL_REVISION
    return snap if all((snap / f).is_file() for f in pins.MODEL_FILES) else None

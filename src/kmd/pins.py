"""Pinned identifiers. Changing any value here changes data and extraction IDs.

The model and dataset revisions are the ones verified on the Afeka VM on 29 Dec 2026
(hf-setup-20261229T143207167792Z.txt). `openai-community/gpt2` is the current Hub name of the
repository that protocol D1 calls `gpt2`.
"""

MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
MODEL_FILES = (
    "model.safetensors", "config.json", "generation_config.json", "merges.txt",
    "vocab.json", "tokenizer_config.json", "tokenizer.json",
)
ATTN_IMPLEMENTATION = "eager"  # D1: pinned attention implementation

DATASET_ID = "Skylion007/openwebtext"
DATASET_REVISION = "79d93d786212f7344586290adb811d4ae6a1762c"
DATASET_N_SHARDS = 80
DATASET_TEXT_COLUMN = "text"


def dataset_shard_name(index: int) -> str:
    """Repository path of one training shard. setup_hf.py verified 80 such files."""
    if not 0 <= index < DATASET_N_SHARDS:
        raise ValueError(f"shard index out of range: {index}")
    return f"plain_text/train-{index:05d}-of-{DATASET_N_SHARDS:05d}.parquet"


# GPT-2 small (D2, D3)
EOT_ID = 50256
VOCAB_SIZE = 50257
N_LAYER = 12
D_MODEL = 768
D_FF = 3072
MLP_PARAMS = D_MODEL * D_FF + D_FF + D_FF * D_MODEL + D_MODEL  # 4,722,432
BUDGETS = {"25%": MLP_PARAMS // 4, "50%": MLP_PARAMS // 2, "100%": MLP_PARAMS}

# Windows and pairs (D5, D6)
WINDOW = 1024
POSITIONS_PER_WINDOW = 64
MAX_PAIRS_PER_LAYER = 500_000

# The tested VM stack (requirements.txt). Recorded, and compared by scripts/check_env.py.
VM_TORCH = "2.14.1+cu126"
VM_PYTHON = "3.12.3"

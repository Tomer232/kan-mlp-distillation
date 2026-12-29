"""Week-1 pipeline for the KAN/MLP distillation project.

Modules
-------
pins        Pinned model, data and environment identifiers (protocol D1, D4).
textnorm    Document normalisation and SHA-256 hashing (D4).
pools       Hash-bucket pool assignment and the leakage check (D4, D33.8).
packing     Pool-specific 1024-token packing with <|endoftext|> at position 0 (D6).
owt         Bounded streaming of the pinned OpenWebText Parquet shards.
build       Streams, normalises, hashes, tokenises and packs pools; writes manifests.
teacher     Frozen GPT-2 teacher: loading, MLP hooks, hook validation, MLP swap (D1, D2).
extract     Activation pairs, fp16 memmaps and position-0 energy diagnostics (D5, D6).
reference_gpt2  Independent NumPy float64 GPT-2 forward pass, for numerical checks.
reference_bpe   Independent GPT-2 byte-level BPE, for tokenizer checks.
envinfo     Environment fingerprint, determinism settings and code revision.
util        Hashing, canonical JSON and atomic directory helpers.
"""

FORMAT_VERSION = 1

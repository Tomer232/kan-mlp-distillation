# Proposed data addendum to D4–D6 (implementation choices)

**Status: PROPOSED, not signed.** These are the choices the week-1 code makes where protocol D4–D6 is silent. They need council review under [`AGENTS.md`](../AGENTS.md) and Tomer's decision **before the production S1 pools are built and before any manifest is published**. Until then:

- The code defaults below are provisional. Every one is recorded in `build.json` / `extract.json` and included in the build or extraction ID, so changing a choice later gives a new ID rather than silently different data.
- Smoke outputs (`--smoke`, under `<workspace>/data/smoke/`) are **disposable**. They are marked `"disposable": true` and carry a `DISPOSABLE.txt`. They are never used for experiments or published. The extraction script refuses to treat a disposable build as a real one.
- This file does not change [`protocol.md`](protocol.md). If the council accepts these choices, they go into the protocol through its changelog.

Each item says what the code does now, the main alternatives, and the reason for the default.

## A. Documents and hashing (D4)

**A1. Normalisation** (`kmd/textnorm.py`, version `nfc+lf+strip/v1`).
- Now: Unicode NFC; CRLF and lone CR become LF; leading and trailing whitespace stripped. Internal whitespace and case are kept.
- The normalised text is both hashed and tokenised, so a manifest hash describes exactly the text whose tokens are stored. The only differences from the raw text are NFC, line endings and outer whitespace.
- Documents empty after normalisation are skipped and counted.
- Alternatives: hash the raw text (no normalisation); hash normalised text but tokenise the raw text; aggressive normalisation (case folding, whitespace collapsing, NFKC) to catch near-duplicates.
- Reason: catches trivially different copies of the same document without changing what GPT-2 reads in any material way.

**A2. Hash to bucket.** SHA-256 of the UTF-8 bytes, read as one big-endian integer, mod 1000 (`int(hexdigest, 16) % 1000`).

**A3. Bucket map** (`kmd/pools.py: DEFAULT_BUCKETS`). Half-open ranges:

| Pool | Buckets | Share | Week-1 target |
|---|---|---|---|
| S1-train | [0, 90) | 9% | 9M tokens (8,789 windows) |
| S1-val | [90, 100) | 1% | 1M tokens (976 windows) |
| S2-val | [100, 110) | 1% | 1M tokens (976 windows) |
| OWT-test | [110, 130) | 2% | not built in week 1 |
| S2-train | [130, 1000) | 87% | sized after the pilot (D4) |

- S1 is split 90/10 **by document** into two separately packed pools, so no window mixes training and validation documents. (Packing S1 first and splitting by window would put documents on both sides of the split.)
- The shares make all week-1 pools fill at about the same streamed volume (about 100M streamed tokens). S2-train gets the rest so that about 1B S2-train tokens need about 1.15B streamed tokens.
- Documents beyond a pool's target are hashed and counted but not tokenised or stored. Their pool membership is still fixed by their hash, so there is no leakage.
- Alternatives: give S1 only 1–2 buckets (about 9M tokens each), which would force streaming nearly the whole corpus to fill it; split S1 train/val with a second hash.

**A4. Stream order and corpus slice** (`kmd/owt.py`).
- Now: shards 0..79 in order, rows in order, through Parquet range reads (`HfFileSystem` at the pinned revision, anonymous). Each pool takes documents in stream order until its target is met. Every stored document records `shard=…,row=…`.
- Consequence: the week-1 pools come from a **prefix** of the corpus. OpenWebText averages about 1.1–1.4k GPT-2 tokens per document, so 100M streamed tokens is less than one shard of about 100k documents. Hashing randomises pool membership but not which part of the corpus is read. If shard order correlates with time or topic, all week-1 pools share that bias.
- Opt-in alternative, already implemented: `--rows-per-shard N` reads only the first N rows of each of the 80 shards, which spreads a bounded sample over the whole corpus. Other alternatives: an explicit seeded shard permutation; round-robin across shards.
- **Decision needed:** keep the prefix, or use `--rows-per-shard` for production builds.

**A5. Literal `<|endoftext|>` in document text.**
- Now: the `tokenizers` GPT-2 tokenizer turns the literal string into the special id 50256. Such documents are **skipped**, and their hash and reason are listed in `<pool>/skipped.tsv`. The packer also refuses any document containing id 50256, so EOT appears only as BOS or as a separator.
- Alternatives: encode the literal as ordinary text (as the reference BPE does); replace it with a space.
- Reason: simplest rule that guarantees D6's EOT semantics; affected documents are rare.

**A6. Duplicates within a pool.** Kept, not deduplicated (D4 only requires that duplicates share a pool). The duplicate count can be computed from `docs.tsv`. Alternative: keep the first copy only.

## B. Packing (D6)

**B1. Layout** (`kmd/packing.py`). Per pool, the content stream is `doc₁, EOT, doc₂, EOT, …`. Window *w* is `[EOT] + content[w·1023 : (w+1)·1023]`.
- Position 0 is always EOT (D6). Documents are separated by EOT and may continue into the next window. A window may therefore start mid-document, directly after BOS.
- If a document boundary falls exactly on a window start, position 1 is the previous document's separator EOT.
- Window counts are exact (target tokens // 1024). The last document is cut at the capacity, and `n_used` records how much of it was stored. A partial final window is dropped and counted.
- Storage: little-endian uint16 `.npy`, shape [n_windows, 1024], memory-mappable.
- Alternatives: one document per window with padding (wasteful); windows aligned to document starts (drops tails); no separator between documents.

**B2. Manifests.** `docs.tsv` (index, SHA-256, source shard and row, n_tokens, n_used, offset into the content stream), `skipped.tsv`, `manifest.json` with file hashes, and `build.json` with the full configuration, pins, environment, code revision and stream statistics. `verify_data.py` checks every hash, BOS at position 0, contiguous offsets, and D33.8.

## C. Activation pairs (D5)

**C1. Seed derivation** (`kmd/util.stable_seed`, `kmd/extract.py`).
- Each draw has its own NumPy `default_rng` (PCG64), seeded with the first 8 bytes (little-endian) of SHA-256 of the canonical JSON `["extract", seed, pool, "windows" | "positions"]`. Default extraction seed: 0.
- This extraction seed is separate from the stage-1/stage-2 final seeds of D27. The same pairs serve every training seed.

**C2. Selection.**
- Windows: drawn without replacement from the pool's windows, then sorted. Defaults: 7,031 S1-train windows and 781 S1-val windows, so 449,984 + 49,984 = 499,968 pairs per layer (proposal: up to 500,000, split 90/10).
- Positions: per window, the first 64 entries of a random permutation of 1..1023, sorted. Position 0 is never a pair (D6). The same windows and positions serve all layers (D5), so one `index.npy` (window, position) per split covers every layer.
- Dense sensitivity mode (`--dense`, block 0): all positions 1..1023 of about 490 windows (440 + 49).
- Only S1-train and S1-val can feed pairs. The code refuses every other pool (D30).

**C3. Teacher numerics.** fp32, eager attention, KV cache off, `torch.use_deterministic_algorithms(True)`, TF32 off, `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Only the trunk runs, up to the last requested block (no `ln_f`, no LM head). The batch size is part of the extraction ID, because a different batch shape may change fp32 rounding.

**C4. Storage.** fp16 `.npy` per layer and split (`layerNN.x.npy` = ln_2 output, `layerNN.y.npy` = MLP output before the residual add). Values outside the fp16 range stop the run. The relative fp16 quantisation error and max |value| per layer are recorded. After writing, the first extraction batch of each split is replayed with the same batch shape and must match bitwise.

## D. Position-0 diagnostic (D6)

Computed over **every** position of the processed windows (not only sampled positions), from the fp32 MLP output y, per block:
- `energy_share_pos0` = Σ_w ‖y_w,0‖² / Σ_w Σ_t ‖y_w,t‖²
- `pos0_to_mean_position_ratio` = mean ‖y_w,0‖² / mean over t ≥ 1 of ‖y_w,t‖²
- `centred_energy_share_pos0`: the same with ‖y − ȳ‖², where ȳ is the mean output over positions ≥ 1 (the D12 FVU denominator)
- the maximum deviation of the position-0 input and output across windows (D6 assumes they are constant), and the fp32 position-0 vectors themselves (`pos0_x.npy`, `pos0_y.npy`)

Smoke evidence only (8 disposable S1-train windows, CPU, 29 Dec 2026), not a result: position 0 carried 64% of block 1's and 97% of block 2's MLP output energy, under 1% from block 6 on, and its input was bitwise constant across windows in every block.

## E. Still open (not decided by this addendum)

- S2-train size (after the pilot, D4) and whether OWT-test is built now or later. It is built only with `--include-test-pool`.
- D8 standardisation statistics (mean, s and the ±3 domain check of students.md §2.3): which tokens they come from (stored pairs or all positions ≥ 1). Not implemented yet.
- Whether to run the RQ1 pilot before student selection (open with the student).

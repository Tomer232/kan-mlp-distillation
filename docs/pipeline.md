# Week-1 pipeline: OpenWebText pools and GPT-2 activation pairs

What exists, how to run it, what is tested, and what is still missing. The design choices that the protocol leaves open are in [`data-addendum.md`](data-addendum.md), **proposed and not yet signed**. Do not build production pools or publish manifests before the council signs it.

## What the code does

| Step | Script | Library | Protocol |
|---|---|---|---|
| Check the environment against the lock | `scripts/check_env.py` | `kmd/envinfo.py` | D1, D32 |
| Check the pretrained teacher and tokenizer | `scripts/check_teacher.py` | `kmd/checks.py`, `kmd/teacher.py`, `kmd/reference_gpt2.py`, `kmd/reference_bpe.py` | D1, D2, D33.1, D33.11 |
| Stream, normalise, hash, assign, tokenise and pack pools | `scripts/prepare_owt.py` | `kmd/owt.py`, `kmd/textnorm.py`, `kmd/pools.py`, `kmd/packing.py`, `kmd/build.py` | D4, D6, D33.8 |
| Extract activation pairs and position-0 diagnostics | `scripts/extract_activations.py` | `kmd/extract.py`, `kmd/teacher.py` | D2, D5, D6 |
| Verify a build and its pairs | `scripts/verify_data.py` | `kmd/build.py`, `kmd/extract.py` | D32, D33.8, D33.11 |
| Tiny end-to-end smoke run (disposable) | `scripts/smoke.py` | all of the above | — |

Pins (`kmd/pins.py`): `openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e` (the repository D1 calls `gpt2`), eager attention; `Skylion007/openwebtext` at `79d93d786212f7344586290adb811d4ae6a1762c`, 80 Parquet shards. Environment lock: [`requirements.txt`](../requirements.txt): the 70 packages of the VM report (pip excluded), with torch pinned to the CUDA 12.6 wheel by URL and SHA-256, plus the hash-pinned Windows CPU wheel and colorama for the laptop.

Outputs go to `<workspace>/data/` (gitignored): `owt/owt-<build id>/`, `pairs/pairs-<extract id>/`, and `smoke/run-<time>/` for smoke runs. On the VM the workspace is `~/kan-mlp-distillation`, never the read-only snapshot `source/<commit>/`. Each ID is a hash of the configuration that produced it, and nothing is ever overwritten.

## Running on the VM

After staging a commit, run this line in Ubuntu with Horizon connected and `<commit>` replaced by the full snapshot directory name. It syncs the snapshot, requires CUDA and copies just the new summary to the laptop through the current Horizon share.

```bash
cd ~/kan-mlp-distillation && python3 -I -B bridge.py && .venv/bin/python -I -B source/<commit>/scripts/smoke.py --device cuda --summary ~/tsclient/tomer/afeka-bridge/download/smoke-$(date +%s).json
```

It stops if the pinned packages differ from `requirements.txt`. It checks the teacher, builds the smoke pools twice from OpenWebText (at most 20,000 documents per build), extracts 8 + 4 windows for all 12 layers twice, and verifies the outputs. The model and sample stay on the VM. Each run also saves a local summary under `data/smoke/`. All outputs are disposable.

Tests on the VM (`-B` and the disabled cache keep the snapshot unchanged, so the bridge's hash check still passes):

```bash
cd ~/kan-mlp-distillation/source/<commit> && ~/kan-mlp-distillation/.venv/bin/python -I -B -m pytest -p no:cacheprovider -W error
```

The pretrained tests use the cached GPT-2 in `~/kan-mlp-distillation/data/hf-hub` (the default cache when running from a snapshot) and never download. `-W error` turns any library warning into a failure; report one rather than removing the flag.

Production commands, **only after the addendum is signed** (each prints its plan and refuses to overwrite):

```bash
PY=~/kan-mlp-distillation/.venv/bin/python; SRC=~/kan-mlp-distillation/source/<commit>
$PY -I -B $SRC/scripts/prepare_owt.py                       # S1-train 9M, S1-val 1M, S2-val 1M tokens
$PY -I -B $SRC/scripts/extract_activations.py --build ~/kan-mlp-distillation/data/owt/owt-<id>   # 12 layers, 18.4 GB
$PY -I -B $SRC/scripts/extract_activations.py --build ... --dense --layers 0 --train-windows 440 --val-windows 49
```

## Running on the laptop (Windows, CPU)

```powershell
.venv\Scripts\python.exe -B -m pytest -W error                 # about 100 tests, 2.5 min with the cached GPT-2
.venv\Scripts\python.exe -I -B scripts\check_teacher.py --offline --device cpu
.venv\Scripts\python.exe -I -B scripts\smoke.py --offline --device cpu   # streams a few thousand documents
```

The laptop `.venv` matches the Windows lines of `requirements.txt` (torch 2.14.1+cpu and the same Hugging Face stack as the VM). Results are not bitwise comparable across machines (D1). Do not run extraction on the GTX 1660 Ti for experiments without a council decision on the hardware.

## Tests

All offline. Synthetic text, local Parquet files and a tiny random GPT-2 built with `transformers`' own `GPT2LMHeadModel` (real module paths and hook points). `tests/test_pretrained.py` additionally uses the real GPT-2 if it is already cached and is skipped otherwise. No test reads evaluation or test data.

| File | Covers |
|---|---|
| `test_textnorm_pools.py` | normalisation; SHA-256 (FIPS test vector); hash mod 1000; Unicode and whitespace variants share a pool; bucket map partition and validation; the leakage checker passes and catches planted leaks |
| `test_packing.py` | BOS at position 0; exact content stream; truncation; offsets and window-to-document mapping; rejects EOT inside documents and ids ≥ 65,536; cleanup on errors; determinism |
| `test_build.py` | stream order and provenance; `--rows-per-shard`; manifests match stored tokens; literal-EOT skip; duplicates in one pool, no cross-pool leakage; bitwise determinism, independent of tokenisation batch size; bounded streaming and early stop; test-pool gate; no overwrite; tamper detection |
| `test_teacher.py` | frozen, eval, eager; hook validation on every layer and its failure on a wrong capture point; D33.1 swap, and a perturbed swap is detected and restored; early stop; the float64 reference matches `transformers`; position-0 inputs constant across windows; determinism |
| `test_extract.py` | selection rules; layout; stored pairs equal independently recomputed fp16 values; bitwise replay of the extraction batch, which catches a different teacher; determinism; batch-size invariance of the selection; position-0 energy equals a brute-force recomputation; only S1 pools allowed; tamper detection; window without BOS refused |
| `test_reference_bpe_env.py` | the reference BPE equals `tokenizers` on a toy vocabulary; the requirements lock for Linux (70 packages) and Windows; torch wheels hash-pinned |
| `test_pretrained.py` | real GPT-2: structure, tokenizer versus reference BPE, hooks on all 12 layers, D33.1 on all 12 layers, float64 reference on logits and every activation pair, the cross-implementation anchor, determinism; the extraction CLI end to end on synthetic windows |

`tests/test_d33.py` and `src/kan_checks/` are a separate, reference-only effort on later D33 items with toy models (see that package's docstring). They are not part of this pipeline.

**Independent numerical reference.** `kmd/reference_gpt2.py` is a NumPy float64 GPT-2 written from the model definition. It reads `model.safetensors` directly and shares no code with `transformers` or torch. On the pinned weights and a 64-token synthetic input, the fp32 teacher agrees with it within 3e-4 on logits (about 2e-6 relative) and within 2e-6 relative on every layer's MLP input and output. A second, separately written float64 implementation gave the anchor in `kmd/checks.py: ANCHOR` (`<|endoftext|>Hello, world!`, mean shifted NLL 4.545371517646288). Ours reproduces it to 2e-15, and the HF teacher to 9e-7. The anchor is cross-implementation evidence, not a published value.

## D33 status for this phase

| D33 item | Status now | What is still needed |
|---|---|---|
| 1. Copy of the MLP swapped in: identical logits (KL < 1e-6), zero MSE | **Done** for all 12 GPT-2 blocks (`mlp_swap_check`; KL = 0 and max logit difference = 0 exactly) and on the tiny model | — |
| 2. In-model MSE at α = 0 equals offline MSE | **Precursor only.** Stored offline pairs equal the in-model activations bitwise on replay (`verify_extraction`) | Students and the stage-2 trainer, then compare the two MSEs on the same tokens |
| 3. Only student parameters change; MSE path local, KL path reaches every student | Teacher frozen and in eval mode is checked | Stage-2 trainer and students |
| 4. Budget counter equals the sum of `requires_grad` parameters | GPT-2 MLP size (4,722,432) is checked | Student code and the width table of students.md |
| 5. KL matches a reference; chunked equals unchunked | Not applicable yet (`kl_teacher_student` exists only for the D33.1 check) | Stage-2 loss code |
| 6. Gradient accumulation equals the full batch | Not applicable yet | Trainer |
| 7. Evaluator scores each token once; matches reference recipes on S2-val | Not applicable yet | Evaluator |
| 8. No document hash in two pools | **Done**: checked at build time and by `verify_data.py`; also checks each hash is in its pool's buckets | Rerun on the production build |
| 9. FLOP count reconciles on the MLP student | Not applicable yet | D21 counter and students |
| 10. Resume equals an uninterrupted run | Not applicable yet (builds and extractions are atomic and never resume) | Trainer checkpointing |
| 11. Fixed seed is deterministic, bitwise | **Done for this phase**: builds, extraction and the teacher forward are bitwise reproducible on one machine and config (tests, and twice in every smoke run) | Trainer, on the VM |

## Known limitations

- **CUDA verification is limited to the disposable sample.** On 29 Dec 2026 the Afeka GRID A100D-20C passed the smoke check at `be8ca13`. The two builds from 2,266 OpenWebText documents matched, as did both extractions. All 12 layers replayed bitwise on the same GPU for 8 training and 4 validation windows. These checks give no evidence of production throughput or student training readiness.
- Week-1 pools come from a prefix of the corpus unless `--rows-per-shard` is chosen (addendum A4).
- Only torch is hash-pinned. The other packages are version-pinned, because their wheel hashes were not recorded on the VM. A full hash lock can be generated there later with `pip install --dry-run --report`.
- Within-pool duplicates are kept, and literal-EOT documents are skipped (addendum A5, A6).
- The D8 standardisation statistics and the students.md §2.3 domain check are not implemented.
- The position-0 vectors are saved for reporting. The frozen bypass buffer itself belongs to the stage-2 code.

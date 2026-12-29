# Experimental protocol (v1.1; v1.2 draft proposed)

This document fixes the decisions that the approved proposal ([`proposal/proposal-v6.md`](../proposal/proposal-v6.md)) leaves open. It does not change the research questions. Each decision has an ID (D1, D2, …) so it can be discussed and changed. Where the proposal already decides something, this protocol follows it. Section K lists every point where the protocol interprets or departs from the proposal.

**Status.** v1.1 is the signed protocol. Council: Claude Opus, GPT-6.3 Astra, Claude Fable 5.2.
- v1.0 was signed by the council and approved by the student on 29 Dec 2026, after these rounds:
  - Round 1: independent reviews of v0.1.
  - Round 2: ratification votes on v0.2.
  - v0.3 resolved every objection from round 2.
  - Round 3: both reviewers signed, conditional on three exact edits (the FLOP convention in D21, the four-contrast rule in D28, and the tie-break in D17). All three were applied, giving v1.0.
- v1.1 (D7, D8, D13 and a section K row) was signed by the council on 29 Dec 2026.
- A **v1.2 draft** (D36, hardware; section L) is proposed and **not signed**. Until the council signs its exact text, v1.1 governs.
- Decisions marked ⚖ were contested at some point; the resolution is noted in each.
- Changes go through the council and are logged in the changelog at the end of this file.

**Hardware.** v1.1 assumed that development and the pilot run on a GTX 1660 Ti (6 GB, no bf16), and that the full grid and the scaling step need a GPU requested from the college. That GPU is now provisioned: an A100 virtual-GPU profile with 20 GiB. The proposed D36 (v1.2 draft) says how the two machines are used. Until D36 is signed, D1, D21 and D26 apply unchanged.

---

## A. Teacher and block definition

**D1. Teacher.**
- Hugging Face `gpt2` (124M), `GPT2LMHeadModel`, with the model and tokenizer revision pinned and the attention implementation pinned.
- Always in `eval()` mode, so dropout is off. The KV cache is disabled during training. All weights are frozen.
- On the GTX 1660 Ti, everything runs in fp32. On a bf16-capable GPU, bf16 autocast is allowed for training, but KL, log-softmax and all evaluations are computed in fp32.
- All arms and seeds of one cell use the same precision, GPU model and package versions.

**D2. What is replaced.** The module `transformer.h[i].mlp`.
- Student input: the output of the frozen `ln_2`.
- Student target: the MLP output after `c_proj`, before the residual addition.
- `ln_2`, attention and the residual stream are untouched.

**D3. Block size and budgets.** One GPT-2 small MLP has P = 768·3072 + 3072 + 3072·768 + 768 = **4,722,432** parameters. The budgets are 25% (1,180,608), 50% (2,361,216) and 100% (4,722,432).

Every tensor with `requires_grad=True` counts against the budget, including KAN-internal LayerNorms and base branches. Frozen buffers (standardisation statistics, fixed grids, the position-0 vector in D6) are reported separately. The width table lists the achieved parameter count and its mismatch from the budget.

## B. Data

**D4. Source and split.**
- Source: OpenWebText (`Skylion007/openwebtext`), with the dataset revision pinned.
- A document's pool is set by the SHA-256 of its normalised text, mod 1000, so duplicate documents always land in the same pool.
- Each pool is tokenised and packed separately. Pool sizes and manifests (document hashes) are published.
- Week 1 streams a hashed subset to uint16 memmaps instead of downloading the full 40 GB.

| Pool | Approx. size | Use |
|---|---|---|
| S1 (train/val 90/10 by document) | 10M tokens | Source for stage-1 activation pairs |
| S2-train | at least R_max × N | Stage-2 training text. R_max is the largest measured A3/A1 FLOP ratio, so A2 never repeats text. Sized after the pilot; at block 0 this may be about 1B tokens. |
| S2-val | 1M tokens | Choosing LR, α, N and the selection ranking |
| OWT-test | 2M tokens | Secondary held-out evaluation; never used for decisions |

WikiText-103, LAMBADA, CNN/DM and WMT-14 are used for evaluation only (see the test firewall, D30).

**D5. Stage-1 activation pairs.** ⚖
- Windows of 1024 tokens (see D6 for the first token).
- A fixed random subset of **64 positions per window** (positions ≥ 1) is kept, so 500k pairs come from about 7.8k windows instead of about 490.
- The same windows and position indices are used for all 12 layers.
- Pairs are stored as fp16 memmap shards with the window and position index of each pair. About 1.5 GB per layer, or 18.4 GB for all 12.
- Sensitivity check, block 0 pilot only: dense extraction (all positions of about 490 windows).

**D6. Position 0.** ⚖
- Every 1024-token window, in stage 1, stage 2 and every evaluation, starts with `<|endoftext|>`.
- The input to each block at position 0 is then one constant vector, so the student is **bypassed at position 0 with the cached teacher output**. That output is 768 values per block, stored as a frozen buffer and reported.
- Position 0 is excluded from MSE, KL, FVU, m0/k0 and the standardisation statistics. NLL evaluation still scores every predictable token.
- Week 1 reports position 0's share of the MLP output energy per block.
- The block-0 pilot repeats A1 and A3 **without** the bypass, as a sensitivity analysis.

Reason: GPT-2's first-position activations are known outliers. Without the bypass, they could create an A3-versus-A1 difference that is an artefact, and one that varies by depth.

## C. Students

**D7. Students.**
- Ordinary students are 768 → h → 768 with one hidden layer: an MLP, and KANs with B-spline (efficient-kan), Gaussian RBF (FastKAN), Chebyshev and rational bases.
- The MLP's three structural settings are its activation: GELU (tanh approximation), SiLU or ReLU.
- The rational family is GR-KAN in the kernel's pole-free form, with groups = 8. Its structural setting is the init of its second activation.
- The Chebyshev and rational students are our own PyTorch layers, used on every machine. The pinned ChebyKAN and `rational_kat_cu` commits are parity references only.
- B-spline is built from `KANLinear` with the standalone scaler off.
- B-spline and Chebyshev add a counted LayerNorm(h) before layer 2.
- The bottleneck KAN is 768 → r (linear) → KAN → 768 (linear).
- Each family has a fixed list of structural settings, written down before stage 1 in [`docs/students.md`](students.md).
- Every family gets the same number of structure × learning-rate trials.
- Widths come from the budget-to-width table, choosing the largest width at or below the budget, subject to implementation constraints.
- Implementations are pinned to fixed commits. Code under unclear licences (ChebyKAN, the rational kernels) is installed as a dependency, not copied into the repo.

**D8. Input standardisation.**
- Mecklenburg reproduction: library defaults, to match the original study.
- Selection and main experiments: per-dimension standardisation, with statistics from S1-train at positions ≥ 1, applied to **every** student, MLP included. It is a frozen buffer.
- A KAN's own internal LayerNorm is kept and counted.
- The fraction of inputs outside the basis domain is logged in both stages.
- **Output scaling.** For selection and main experiments, every student predicts (y − ȳ)/s, where:
  - ȳ is the per-dimension target mean
  - s = sqrt(mean over tokens and dimensions of (y − ȳ)²), one scalar per block

  Both come from S1-train at positions ≥ 1, are stored as frozen buffers and are reused unchanged in stage 2. The affine is undone before every loss and metric, and before insertion into the model, so the loss stays raw MSE. The Mecklenburg reproduction keeps library defaults.

**D9. Initialisation.** Random initialisation for all students, as in Mecklenburg (2024). An MLP initialised from a subset of the teacher's neurons may be reported as an extra reference only.

**D10. Noise reference.** Each weight and bias tensor of the original MLP is perturbed with Gaussian noise of σ × std(tensor), σ ∈ {0.1, 0.3, 1.0}. σ = 1.0 reproduces Mecklenburg (2024). No training is involved.

## D. Stage 1 (offline)

**D11. Training.**
- AdamW with weight decay 0, batch 512, exponential decay 0.95 per epoch, up to 50 epochs. Training extends to 100 epochs if validation is still improving at 50; the number of cap hits is reported.
- Early stopping on S1-val MSE (patience 5), restoring the best checkpoint.
- Learning-rate grid {3e-4, 1e-3, 3e-3} for every family. If any family's best value is at the edge of the grid, the grid is extended by one step **for every family**, so the number of trials stays equal.
- On the GTX 1660 Ti, a batch of 512 may be reached by accumulation.

**D12. Block-level metric.** Raw MSE, and **FVU = Σ‖y − ŷ‖² / Σ‖y − ȳ‖²**, where ȳ is the per-dimension target mean. Both are computed on S1-val at positions ≥ 1.

**D13. Student selection.**
- Within each family, the best structural configuration is chosen on S1-val FVU, averaged over blocks 0, 6 and 11 and the three seeds.
- Families are then ranked by **plug-in ΔNLL on S2-val** (the A0 student inserted into the model, mean over blocks 0, 6 and 11), because the premise of the project is that MSE alone misleads. Ties are broken by inference FLOPs, then latency.
- The best MLP and the best KAN per budget go forward, and the **same configuration is used at every depth and in the multi-block cells**, so architecture changes don't masquerade as depth effects.
- The KAN carried into stage 2 is the best-ranked family with per-edge learnable functions: B-spline, RBF, Chebyshev or bottleneck.
- GR-KAN is ranked and reported, labelled "MLP with learnable group-rational activations", but it can't take the KAN slot.
- The unrestricted winner, GR-KAN included, is also reported.
- Selection never uses WikiText-103 or any other test set.

**D14. Equal-FLOP comparison.** For each selected KAN, an MLP with the nearest analytical inference FLOPs per token is also trained in stage 1, and both are reported, with the achieved mismatch. RQ1 uses the parameter-matched students. The equal-FLOP comparison is reported in the selection results and Pareto fronts.

## E. Stage 2 (in-model)

**D15. Loss.** `L(α) = (1−α)·MSE/m0 + α·KL(p_t‖p_s)/k0`.
- Forward KL at temperature 1. MSE is averaged over dimensions and tokens. Both are averaged over positions ≥ 1 (D6).
- Only student parameters are updated.
- KL is computed in chunks of positions against the detached teacher logits, so the full [tokens × 50,257] tensor never sits in memory at once.

**D16. m0 and k0.**
- Computed once per stage-1 checkpoint, on the **first 100 batches of the S2-train stream**, with the student frozen and before any update. These batches are then used for training as normal.
- The values are shared by every arm that starts from that checkpoint.
- A zero or non-finite denominator stops the run with an error.
- On a fixed diagnostic batch set, every 100 updates and outside the matched FLOPs, log: the effective weight ratio (α/k0) : ((1−α)/m0), the unweighted and weighted gradient norm of each term, and the cosine between the two gradients.

**D17. Optimiser and learning rate.** ⚖ (Resolution: Astra's shared rate is primary, because the proposal requires that "the only difference between A1 and A3 is the loss" and the same learning-rate schedule for all arms. Fable's concern that a shared rate could handicap the MSE control is covered by a second rule in the confirmatory test.)
- AdamW (weight decay 0, gradient clipping 1.0), 100 warm-up steps, then a **constant** learning rate. The same schedule is used for every arm.
- Grid: the same 3-point log grid, centred during the pilot and then frozen.
- **Shared rate (primary).** Per cell, using the tuning seed (D27), every grid value is run for A1, A3 (α = 0.5) and A4 to N. The shared rate is the one with the best mean S2-val NLL rank across these three. It is used for every confirmatory arm, A2 and all α included. Ties in mean rank are broken by the lower mean S2-val NLL across the three arms, then by the smaller rate. A diverged run takes the worst rank.
- Every cell where the shared or MSE-favoured rate sits on the edge of the grid is reported. Because A1 can get its own best rate and A3 cannot, the control is conservative against KL, and the thesis says so.
- **MSE-favoured rate (control check).** Per cell, the rate that minimises A1's own S2-val NLL is also recorded. If it differs from the shared rate, A1 and A2 are run with it as well (three final seeds), and D28 requires KL to beat these runs too.
- Pilot check: A1 and A3 are repeated with cosine decay to zero at N. If the A1-versus-A3 contrast moves by more than the seed spread, all arms switch to decayed, separate runs.

**D18. Stage-2 length N.** ⚖
- N is set on four pilot cells: blocks 0 and 11 × MLP and KAN at 25%.
- Candidate horizons are {1, 2, 4, 8, 16, 32}M tokens.
- For each arm, let g(n) = max(ΔNLL on S2-val at n tokens, 0). The criterion holds at n if g(n) = 0 or [g(n) − g(2n)] / g(n) < 0.05.
- N_cell is the first n up to 16M at which the criterion holds for **both A1 and A3 (α = 0.5)**. A cell that never meets it gets N_cell = 32M.
- N = max over the four cells.
- N is frozen before any confirmatory run, and is the same for all arms except A2.
- Pilot order: batch shape (D19), then learning rate (D17), then N, then the learning rate is checked again at N.

**D19. Batch shape.** ⚖
- 1024-token windows. Tokens per update are equal across arms, reached by gradient accumulation.
- The value is chosen in the pilot from {4,096, 8,192, 32,768} as the best for **A1** at a fixed token budget, with A3 reported at each candidate. The default is 8,192 if the pilot is inconclusive.
- Budgets are rounded to complete updates.

## F. Ablation arms

**D20. Arms.** All arms start from the same stage-1 checkpoint and see the same S2-train stream in the same order.

| Arm | Loss | Budget |
|---|---|---|
| A0 | none | 0 |
| A1 | α = 0 | N tokens |
| A2 | α = 0 | Continues on **fresh** S2-train text until its cumulative training FLOPs equal A3's at N. The MSE plateau (D22) is recorded along the way and does not stop the run. |
| A3 | 0 < α < 1 | N tokens. Fixed α = 0.5, plus the selected best α (D27) |
| A4 | α = 1 | N tokens |

- All arms are scored at their final checkpoint. Best-on-validation checkpoints are a sensitivity analysis.
- Sensitivity check, in 2 cells: A2 that replays the A1 text instead of seeing fresh text.

**D21. FLOP rule.** ⚖
- Training FLOPs are measured with PyTorch's `FlopCounterMode`, as the proposal says. Explicit formulas are added for operations it doesn't count: basis-function evaluation, elementwise operations, and recomputation from gradient checkpointing.
- The explicit formulas use the pinned PyTorch counter's convention (one multiply-add = 2 FLOPs).
- A per-primitive cost table is frozen before stage 2.
- Before any compute-matched run, a matrix multiplication of known size must reproduce the analytical count of 2mnk FLOPs.
- MSE-only steps run the forward only up to the last replaced block and compute no logits.
- Checkpoint recomputation is added only where the counter misses it.
- The count is reconciled against an analytical count and measured wall time.
- The count covers everything a step actually executes:
  - teacher forwards (for p_t and for the local MSE targets)
  - the modified forward through intervening frozen blocks
  - backward through frozen layers (activation gradients only)
  - student forward and backward
- Work shared between the teacher and the modified model is counted once.
- Calibration, diagnostics and evaluation are excluded from matching but reported.
- A2 stops at the nearest complete update, and the residual mismatch is reported.

**D22. MSE plateau.**
- After N, the MSE-only run is evaluated on S2-val every 100 updates.
- It has plateaued after 5 consecutive checks without a 0.1% relative improvement in validation MSE.
- If the plateau isn't reached by the A2 horizon, the run continues up to a cap of 2× the A2 horizon. A plateau not reached by the cap is reported as censored.
- The plateau checkpoint is a diagnostic only. It never replaces A2.
- Beyond the A2 horizon, the diagnostic run may replay S2-train text if fresh text runs out. Replayed tokens are reported.

## G. Several blocks

**D23. Conditions.**
- One block: blocks 0, 6 and 11.
- Several blocks: 3 contiguous blocks at each depth, {0,1,2}, {5,6,7} and {9,10,11}.
- Extension, on the college GPU only: all 12 MLPs replaced.

**D24. Training with several blocks.** ⚖
- Stage 1: each student is trained independently on clean teacher activations, reusing the activation shards.
- Stage 2: all students are trained jointly.
- MSE target for each student: the frozen original MLP applied to the input that actually reaches that student, detached.
- **The MSE path is strictly local.** On the MSE path, each student's input is also detached, so α = 0 is genuinely layer-wise training. Only the KL term back-propagates through other students and intervening blocks.
- MSE term: the mean over blocks of each block's MSE divided by its own m0. There is no second normalisation of the total.
- KL: against the untouched teacher.

## H. Evaluation and statistics

**D25. Primary metric: ΔNLL on WikiText-103 test.**
- Dataset `Salesforce/wikitext`, `wikitext-103-raw-v1`, test split. The text is rebuilt into its 60 articles, and each article is evaluated separately, with the context reset per article.
- Windows of 1024 tokens (BOS + 1023), stride 512. The first window scores all its tokens; each later window scores only its last 512 new tokens. Every target is scored exactly once.
- Corpus NLL = total NLL / number of scored tokens. ΔNLL is the modified model's corpus NLL minus the teacher's.
- Perplexity is reported alongside.

**D26. Secondary and tertiary metrics.**
- Secondary:
  - ΔNLL on OWT-test
  - KL(p_t‖p_s) and top-1 agreement on OWT-test
  - block FVU
  - LAMBADA accuracy: `EleutherAI/lambada_openai` test (5,153), counted correct only if every token of the final word is the greedy prediction, no stop-word filter
- Tertiary: CNN/DM ROUGE and WMT-14 FR-EN BLEU, on predeclared final checkpoints only (A1, A2, A3 at α = 0.5 and at best α, per cell).
  - On the college GPU, the full test sets are used. Without it, a fixed seeded subset of 1,000 examples is used and labelled as such.
  - Prompts, decoding (greedy), truncation and metric versions are fixed in an appendix before any test run.
- Cost metrics follow proposal Table 3. All latency numbers come from one named machine.

**D27. Seeds and choice of α.** ⚖
- One **tuning seed** (used for LR and batch-shape choices) plus **three prespecified final seeds**.
- A final seed sets stage-1 initialisation, stage-2 data order and the diagnostic batches through independent named RNG streams. It is shared across arms, so A1(s) and A3(s) are paired.
- Coarse α grid {0, 0.25, 0.5, 0.75, 1}, run in **every cell with all three final seeds**.
- α* is the interior value with the best seed-mean S2-val NLL.
- Refinement adds one value: 0.1 if α* = 0.25, 0.9 if α* = 0.75, and none if α* = 0.5. α* is then chosen again over all interior values tried.
- The best α including the endpoints 0 and 1 is reported separately.
- Compute fallback, declared before any stage-2 run: A0, A1, A2, A3 (α = 0.5), A4 and A3 at the selected α* keep all three seeds. The other α values are screened with the tuning seed only.

**D28. Decision rule for RQ1.** ⚖
- **Confirmatory contrast (one test).** Δ1 = NLL(A1) − NLL(A3, α = 0.5) and Δ2 = NLL(A2) − NLL(A3, α = 0.5), averaged with equal weight over the eligible cells and the three seeds.
- **KL helps overall** only if the 95% CI lower bound of both Δ1 and Δ2 is above 0. - Where D17 adds MSE-favoured-rate runs, the test is repeated with Δ1′ and Δ2′. These are the same pooled contrasts, with A1 and A2 replaced by their MSE-favoured-rate runs in every cell that has them, and unchanged in the other cells.
- KL helps overall only if the 95% CI lower bounds of all four contrasts (Δ1, Δ2, Δ1′, Δ2′) are above 0. The per-cell label applies the same replacement.
- **Bootstrap.** Hierarchical, with 10,000 resamples:
  - The three seed IDs are resampled as paired units, jointly across all cells and arms, because seeds share initialisations and data orders.
  - Article IDs are resampled independently, jointly across all cells, arms and seeds.
  - The token-weighted corpus NLL is recomputed each time.
  - With three seeds, this understates seed variance by about a third, which is reported as a limitation.
- **Eligible cells.** A cell is "no headroom" only if its seed-mean A0 ΔNLL on S2-val is below **both** 3× the SD of that quantity across the three final seeds **and** 0.01 nats. Such a cell is excluded from the pooled contrast but still shown in the map.
- **Per-cell results are exploratory.** They are shown as estimates with CIs. A cell is called "KL helps" only if both CIs lie wholly above 0 and both contrasts are positive in each of the three seeds.
- **Secondary.** The best-α A3, the A1 plateau, A4, and the ratio (A1 − A0)/(A3 − A0) with its CI.

**D29. Interactions (RQ3).**
- H3 contrasts are prespecified: early versus late blocks, 25% versus 50%, and one versus several blocks.
- Each claim needs a paired CI on the **difference** of effects, not "significant here, not there".
- Each effect is reported next to the A0 damage in the same cell.
- Depth comparisons use the A1 contrast, because A2's horizon differs a lot by depth.

**D30. Test firewall.**
- Week-1 headroom checks, the pilot, LR, N, batch shape, selection and α all use S2-val only.
- Blocks 0, 6 and 11 are kept regardless of what the headroom table shows.
- Test sets (WikiText-103, LAMBADA, CNN/DM, WMT, OWT-test) are evaluated only after the configuration of the run is frozen.

**D31. Failures.** Diverged or non-finite runs count as that configuration's result and are reported. There are no silent reruns and no seed replacement. Recovery rules: resuming from the last checkpoint with the same RNG state is allowed after a crash, but not after divergence.

## I. Engineering conventions

**D32. Runs.**
- Each run's ID is the hash of its resolved config, code revision, model and data manifests, and dependency lock.
- `runs/<id>/` (gitignored) stores the config, `metrics.jsonl`, the checkpoint, and the optimiser and RNG state.
- A completed run is skipped only after an integrity check. Failures are recorded.

**D33. Mandatory tests before experiments.**
1. Swapping in a copy of the original MLP gives identical logits (KL < 1e-6) and zero MSE.
2. For one block at α = 0, in-model MSE equals offline MSE on the same tokens.
3. Only student parameters change during stage 2. In multi-block cells, the MSE path sends no gradient to other students (D24), and the KL path reaches every student.
4. The budget counter equals the sum of `requires_grad` parameters.
5. KL matches an independent reference implementation. Chunked KL equals unchunked KL.
6. Gradient accumulation equals the full batch.
7. The evaluator scores each target token exactly once. On **development data** (S2-val), it matches independent reference implementations within tolerance: lm-evaluation-harness for LAMBADA-style scoring, and the Hugging Face strided-perplexity recipe for NLL. The gap to the published GPT-2 numbers, which used detokenisers and a stop-word filter, is checked only after configurations are frozen (D30), and is explained, not matched.
8. No document hash appears in two pools.
9. The FLOP count reconciles with the analytical count on the MLP student.
10. A checkpoint resume equals an uninterrupted run. A1 equals the A2 run at N whenever their learning-rate trajectories are identical through N.
11. A fixed seed is deterministic, bitwise on one machine and config.

*Reference checks (v1.2 draft note).* [`src/kan_checks/`](../src/kan_checks/__init__.py) holds reference implementations and check functions for items 2–7 and 9–11. [`tests/test_d33.py`](../tests/test_d33.py) runs them on a small synthetic model, with deliberately broken variants for many checks. These are **reference-only**. D33 is met only when the production code passes the corresponding checks on GPT-2, including the D6 bypass and D8 transformations where applicable. Coverage and limits are listed in the package docstring.

## J. Compute fallback and later protocol versions

**D34. Fallback order**, used if compute runs short. Declared now so that cuts aren't chosen after seeing results:
1. Coarse-α sweep at one seed (D27).
2. Drop the all-12 cell.
3. Drop the 50% budget in multi-block cells.
4. Drop GPT-2 large and Pythia 1B.
5. Generation tasks on 1,000-example subsets.

The single-block, 25%-budget cells are never cut.

**D35. Scaling.**
- A protocol v2 (module paths, tokenizers, context lengths, the parallel-residual adapter for Pythia) is written before the scaling step.
- The scaling cells are the cells with the largest and smallest S2-val KL effect on GPT-2 small, with ties broken by cell order.
- Depths are mapped proportionally.
- Effects are compared within a tokenizer. Cross-family comparisons use bits per byte.

## K. Interpretations of and departures from the proposal

| Item | Proposal | Protocol | Reason |
|---|---|---|---|
| Text budget | "Up to 500,000 tokens sampled per studied layer" | Read as the number of activation pairs per layer. Stage-2 text comes from a separate, larger pool. | The proposal gives no size for the stage-2 "new text" |
| Position 0 | Not mentioned | BOS at every window; the student is bypassed at position 0 with a constant (D6) | Removes a known outlier artefact; the constant is reported |
| FLOP counting | "Measured with the PyTorch FLOP counter" | Counter plus explicit formulas for operations it misses (D21) | The counter gives zero FLOPs to elementwise and basis operations |
| A3's α in the main test | A3 at the α chosen on validation | Confirmatory test uses fixed α = 0.5; the validation-selected α is secondary (D27, D28) | Selecting α gives A3 an extra tuned hyperparameter that A1 and A2 don't have |
| Decision rule | "A3 better than both A1 and A2", paired bootstrap | A pooled confirmatory contrast, which must also hold against MSE-favoured-rate controls (D17, D28) | Stricter; rules out a learning-rate handicap on the control |
| Seeds in the α sweep | Three seeds for every arm | Three seeds for every α; under the compute fallback only, the non-confirmatory α values are screened with one seed (D27) | Fallback only, declared in advance |
| Stage-2 text size | Not stated | S2-train is at least R_max × N tokens (D4) | A2 must see fresh text up to the FLOP match |
| Pooled test | Paired bootstrap | Hierarchical bootstrap over seeds and articles; cells without headroom excluded from the pooled test (D28) | Captures seed variance |
| KAN carried into stage 2 | The best KAN, any family, rational included | The best family with per-edge learnable functions; GR-KAN is reported but can't take the slot (D13) | GR-KAN is within 100 parameters of an MLP, so it would make RQ3's student-type factor compare two nearly identical networks |
| CNN/DM, WMT | Full test sets | Full sets on the college GPU; a labelled 1,000-example subset only as a fallback (D26) | Generation cost |

## L. Hardware (v1.2 draft, proposed, not signed)

**D36. Machines, precision and timing.** This draft requires council sign-off and Tomer's approval. It authorises no runs. Where it is silent, v1.1 applies.

**Hardware and eligibility**
- The college GPU in D23 and D26 is Afeka's time-sliced GRID A100D-20C vGPU (20 GiB, 16 vCPUs, 64 GB host RAM). It is the intended device for the entire GPT-2 small pilot and grid. Compute availability varies with other tenants. The Windows CPU environment is for development and verification only.
- The GTX 1660 Ti (6 GB) is the fallback. Before any pilot, selection, grid or latency measurement on any machine, require council approval of its environment lock and passing production D33 checks there. A lock for CPU tests does not cover the GTX. A new platform needs separate review. Disposable engineering checks may establish readiness.
- Without the college GPU, omit the all-12 extension (D23). D26 uses the same labelled, seeded 1,000-example subsets across final checkpoints if the college GPU is unavailable for generation. Freeze that choice before test access. If compute runs short, D34 sets the cut order.

**Precision and comparisons**
- Use D1's fp32 option throughout GPT-2 small, including extraction, cached statistics, stage 1, selection, the pilot, stage 2, logits, losses and evaluation. Disable autocast and TF32 for matmul and cuDNN, with float32 matmul precision set to `highest`. Higher precision is allowed for diagnostic reductions. D5 still stores pairs in fp16. Native BF16 support alone does not establish student or gradient accuracy. Any switch requires a separately reviewed amendment and checks on the proposed precision path before use.
- All runs in one D13/D14 comparison, including every family, seed, block and plug-in evaluation, share one device, precision and lock. Record the origin of each stage-1 checkpoint and verify off-VM copies of checkpoints and manifests before relying on them. Stage 2 uses the same frozen inputs across arms.
- Declare the device, lock, precision and micro-batch shape before each cell's first tuning run. Keep them fixed through D16 calibration, D17 tuning and all arms, α and seeds. D19's pilot compares effective batch sizes by accumulation. If fallback is necessary, declare it between cells. Do not combine partial results across machines.
- Before the first cell on a replacement device, repeat the D18 learning-rate check at the frozen N on the four D18 pilot cells, using the original grid and frozen tokens per update. Report edge optima and retain the grid as in D17. Do not reselect N or the effective batch size. **Each cell still selects its own shared and MSE-favoured rates under D17.** If the frozen design cannot run, pause for review.
- If the grid spans devices, retain D28's pooled rule and report descriptive contrasts by device where estimable. Label comparisons spanning devices as device-confounded, including D29 interactions and D35 scaling-cell selections. Do not attribute such differences solely to architecture or depth.

**Reproducibility and interruption**
- Include the declared GPU model/profile, precision, TF32 and determinism settings and batch shape in the resolved D32 config. Record the observed hardware, driver, CUDA and package versions at launch and resume. Use deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8` and cuDNN benchmarking off. Verify repeatability on each machine (D33.11). If a required operation lacks a deterministic implementation, stop for review.
- On a driver, CUDA, lock or hardware change, stop the affected comparison. No cross-environment resume or reuse of a completed result under a mismatched environment. Revalidate the environment and D33. If continuing on the changed setup, declare a new configuration with a distinct environment revision in D32 and restart the entire interrupted comparison or cell, including tuning. Record all interrupted attempts. An unchanged-environment crash follows D31, including out-of-memory errors. Divergence and non-finite runs remain results under D31.

**Timing**
- Match training compute by D21 counted FLOPs. Investigate and report discrepancies with analytical counts and wall time. Shared-VM training time is a sanity check and planning input, never a substitute for counted FLOPs. Report GPU-hours with device and contention caveats. Recheck memory and runtime on 20 GiB before scaling (D35).
- Use the dedicated GTX 1660 Ti PC for all D26 CPU and GPU latency results and the D13 latency tie-break, subject to the eligibility requirements above. Before selection, fix the benchmark settings and measure the original MLP twice on different days. On each processor require the larger session median to be at most 1.10 times the smaller. This is a prespecified stability screen, not a measured property. If the PC is unavailable, ineligible or fails, pause latency reporting and any latency-dependent tie-break for council review. Do not silently substitute VM timings.

---

## Changelog

| Version | Date | Change |
|---|---|---|
| v1.0 | 29 Dec 2026 | Signed by the council after three rounds; approved by the student. |
| v1.1 | 29 Dec 2026 | From the student-design review ([`docs/students.md`](students.md)), signed by the council: D7 (MLP activations, GR-KAN axis, own Chebyshev and rational layers, scaler off, hidden LayerNorm), D8 (output scaling), D13 (selection averaged over blocks; GR-KAN can't take the KAN slot); new section K row. |
| v1.2 draft | 29 Dec 2026 | **Proposed, not signed.** D36 names the provisioned vGPU, uses D1 fp32 throughout GPT-2 small to keep comparisons consistent, preserves per-cell D17 tuning on fallback and separates shared training time from dedicated latency measurements. It defines interruption and comparison rules because the VM is shared and managed by IT. The D33 note distinguishes synthetic references from production evidence. The status and hardware notes now reflect v1.1 and provisioning. |

# Student families, structural settings and budget-to-width table (v1.0)

Implements protocol decisions D3, D7, D8, D13 and D14 for GPT-2 small. Everything here is fixed **before stage 1** (D7). The scaling teachers get their own table in protocol v2.

**Status.** v1.0, 29 Dec 2026. Council: Claude Opus, GPT-6.3 Astra, Claude Fable 5.2.
- v0.1 reviewed by both.
- v0.2 merged both reviews.
- Sign-off: both reviewers accepted every resolution in section 8 and every amendment in section 7, conditional on exact edits. All edits are applied here.
- The section 7 amendments are applied to the protocol as v1.1.
- ⚖ marks points where the two reviewers disagreed.

## 1. Verified parameter formulas

Checked against each library's source on 29 Dec 2026, for a layer with `i` inputs and `o` outputs. Only `requires_grad=True` tensors count (D3).

| Family | Source | Trainable parameters, as used here | Frozen, reported separately |
|---|---|---|---|
| MLP | own code | i·o + o | none |
| B-spline | efficient-kan `KANLinear`, `enable_standalone_scale_spline=False` | i·o·(G + k + 1). No bias. | `grid` |
| Gaussian RBF | FastKAN `FastKANLayer` | 2i (LayerNorm on the RBF branch) + i·o·G + i·o + o | `grid` (`requires_grad=False`) |
| Chebyshev | own layer after ChebyKAN | i·o·D + o (the degree-0 term folded into a bias; see 2.4) | none |
| Rational | own layer in the `rational_kat_cu` kernel's form, plus `nn.Linear` | 6 shared numerator coefficients + 4·groups denominator coefficients per activation, plus the linears | none |

Every hidden LayerNorm added below is affine and counted.

GPT-2 small block: P = 4,722,432; budgets 1,180,608 (25%), 2,361,216 (50%), 4,722,432 (100%).

## 2. Structural settings (3 per family)

All students are 768 → h → 768 (D7). Each family gets 3 structures × 3 learning rates = 9 stage-1 trials per budget (D11).

| Family | Varied | Values | Fixed |
|---|---|---|---|
| MLP | activation | GELU (`approximate="tanh"`, as in GPT-2), SiLU, ReLU | PyTorch default init |
| B-spline | grid size G | 3, 5, 8 | k = 3; grid range R (2.3); spline scaler off (2.4); LayerNorm(h) before layer 2 ⚖ |
| Gaussian RBF | centres G | 4, 8, 12 | grid range R; library LayerNorm on the RBF branch of both layers, SiLU base branch on the raw layer input; no extra LayerNorm |
| Chebyshev | degree D | 2, 3, 5 | tanh squashing; polynomial recurrence, not acos/cos (2.5); degree-0 term as a bias ⚖; LayerNorm(h) before layer 2 ⚖; fp32 |
| Rational (GR-KAN) | init of the second activation | swish, relu, gelu | groups = 8; first activation initialised to identity; safe denominator (2.6); PyTorch default init for the linears |
| Bottleneck KAN | rank r | 64, 128, 256 | 768 → r (biased linear) → FastKAN r → h → r (G = 8, range R) → 768 (biased linear). The inner family is fixed in advance. |

**2.1 Reproduction.** The Mecklenburg reproduction uses FastKAN with library defaults and a GELU MLP, separately from this table.

**2.2 Initialisation.** Library defaults, pinned and recorded. FastKAN uses spline std 0.1; Chebyshev uses std 1/(i·D) on the non-constant coefficients. Before freezing, a check on S1-train records each family's initial output RMS, grid occupancy and gradient norm.

**2.3 Grid range R.** R = [−3, 3] on standardised inputs. A week-1 check runs before any training: if more than 1% of standardised S1-train inputs fall outside [−3, 3], then R = [−4, 4] for every grid family. That widens FastKAN's RBF from 2.0 / 0.86 / 0.55 to 2.67 / 1.14 / 0.73 for G = 4 / 8 / 12. Both stages log the out-of-domain fraction for both layers, and for GR-KAN the fraction of pre-activations outside R.

**2.4 Redundant parameters.**
- efficient-kan's `spline_scaler` multiplies into `spline_weight`, so it is redundant. Leaving it on would cost B-spline 7.7–12.5% of its budget, so it is turned off.
- The degree-0 Chebyshev coefficient is constant per edge, so i·o parameters act as an o-dimensional bias, 17–33% of the budget. ⚖ v0.2 folds it into one bias per output, initialised to zero. This is functionally identical and frees that budget.
- The student is built from `KANLinear` layers directly, because the `KAN` wrapper hides the scaler flag.
- Only parameters that are redundant for **every** input are removed. B-splines sum to 1 inside the grid, so efficient-kan keeps a similar constant direction per edge within the domain (8–14% of the budget). It stays, because it is not exactly redundant outside R and is that layer's only bias. This is reported as a limitation.

**2.5 Chebyshev stability.** The upstream layer computes cos(n·acos(tanh x)). acos has an infinite derivative at ±1, and fp32 tanh returns exactly 1.0 for |x| ≳ 9, so the backward pass can give NaN, which counts as a final result under D31. The recurrence T₀ = 1, T₁ = t, Tₙ = 2t·Tₙ₋₁ − Tₙ₋₂ with t = tanh x is equivalent and has bounded gradients.

**2.6 Rational layer.**
- The `rational_kat_cu` Triton kernel computes P(x) / (1 + Σ|b_j|·|x|^j), which has no poles. Its shipped PyTorch fallback uses signed powers instead, so the two differ: −0.202 against −0.142 at x = −1 with the gelu init, and the fallback can divide by zero.
- We write our own layer in the kernel's form: fp32, 2-D and 3-D input, and an |x| gradient of +1 at 0 as in the kernel. Identity init sets all b_j = 0, and PyTorch's `abs` gradient would freeze them there.
- A Linux test checks forward and backward parity with the kernel, including negative inputs and zero coefficients, and the determinism of the kernel's atomic reductions (D33.11).
- The kernel's "gelu" init isn't GELU under this denominator: it gives 1.57 at x = 2 (true 1.95) and turns negative past x ≈ 6. It stays only as one labelled setting. The swish and relu inits are faithful.

## 3. Width rule

h is the largest hidden width whose trainable parameters are at or below the budget, subject to implementation constraints. For GR-KAN, h must be a multiple of `groups`, because the kernel indexes `D // groups`. Achieved parameters and mismatch are reported.

## 4. Width table (GPT-2 small)

| Student | h @ 25% | h @ 50% | h @ 100% | Max shortfall |
|---|---:|---:|---:|---:|
| MLP | 767 | 1,535 | 3,072 | 0.08% |
| B-spline G = 3 / 5 / 8 | 109 / 85 / 64 | 219 / 170 / 128 | 439 / 341 / 256 | 0.71% |
| RBF G = 4 / 8 / 12 | 153 / 85 / 59 | 307 / 170 / 118 | 614 / 341 / 236 | 0.35% |
| Chebyshev D = 2 / 3 / 5 (degree 0 folded) | 383 / 255 / 153 | 767 / 511 / 307 | 1,535 / 1,024 / 614 | 0.37% |
| *Chebyshev, library degree 0 (if ⚖ is rejected)* | *256 / 192 / 128* | *512 / 384 / 256* | *1,024 / 768 / 512* | *0.06%* |
| GR-KAN (g = 8) | 760 | 1,528 | 3,064 | 0.99% |
| Bottleneck r = 64 / 128 / 256 | 936 / 425 / 170 | 1,958 / 937 / 426 | 4,002 / 1,961 / 938 | 0.19% |

These numbers were computed by hand from the formulas in section 1 and checked independently by both reviewers. The budget code, written in week 1, must reproduce them (D33.4).

## 5. Analytical expectation: equal parameters ≈ equal FLOPs

In every family here, nearly all compute is one matrix multiplication over the expanded basis, so analytical FLOPs per token should stay close to 2 × params. The rough scratch estimate (one FLOP per transcendental, spline scaler off) puts the equal-FLOP MLP partners at 25% near h ≈ 700–780, against 767 for the parameter-matched MLP.

**These numbers are provisional.** The equal-FLOP partner widths and the deviations from 2 × params will be regenerated with the frozen D21 cost table. Basis-evaluation costs, such as Cox–de Boor at G = 8, are not negligible at small h.

The exception is B-spline. Cox–de Boor adds about 6–12%, so its partner lands near h ≈ 800–860, above the 25% budget, and always needs a separately trained, over-budget partner.

The equal-FLOP comparison (D14) is therefore expected to nearly coincide with the equal-parameter one for RBF, Chebyshev, GR-KAN and the bottleneck, but not for B-spline. The real cost difference is expected in memory traffic and latency: efficient-kan, for example, materialises a batch × i × (G + k) basis tensor. That supports the proposal's rule to measure latency rather than infer it from FLOPs.

D21's per-primitive cost table must use executed costs:
- Cox–de Boor: 7–9 operations per basis value per level, plus interval comparisons.
- RBF: subtraction, division, square, negation and exp.
- Chebyshev recurrence: 2 multiplies and 1 subtraction per degree.
- Rational: 9 FMAs, 5 absolute values and 1 division per element.
- Also counted: biases, branch additions, LayerNorm reductions and external standardisation.

## 6. Selection and the equal-FLOP partners

- **Within a family**, the best structure per budget is chosen on S1-val FVU, averaged over blocks 0, 6 and 11 and the three seeds.
- **Families** are ranked by plug-in ΔNLL on S2-val (D13).
- **Bottleneck.** The inner family is FastKAN, fixed in advance. If another basis wins the family ranking, one bottleneck run with that basis at the best r is reported as exploratory.
- **Equal-FLOP partners (D14).** For each selected KAN at each budget, an MLP with the selected activation and the nearest analytical FLOPs is trained in stage 1. The parameter-matched MLP is reused only when its width is also the nearest analytical-FLOP match. A selected B-spline student always gets its own partner (section 5).

## 7. Proposed protocol amendments (v1.0 → v1.1, need a council vote)

| ID | Amendment | Reason |
|---|---|---|
| D7 | "Ordinary students include an MLP with three activations (GELU tanh-approx, SiLU, ReLU) as its structural settings. The rational family is GR-KAN in the kernel's pole-free form, with groups = 8 and the second activation's init as its structural setting. The Chebyshev and rational students are our own PyTorch layers, used on every machine; the pinned ChebyKAN and `rational_kat_cu` commits are parity references only. B-spline is built from `KANLinear` with the standalone scaler off. B-spline and Chebyshev add a counted LayerNorm(h) before layer 2. Full settings: docs/students.md." | Equal trials per family; the original groups axis gave three near-identical trials |
| D8 | "For selection and main experiments, every student predicts (y − ȳ)/s, where ȳ_d is the per-dimension target mean and s = sqrt(mean over t, d of (y_td − ȳ_d)²). Both statistics come from S1-train at positions ≥ 1, are stored as frozen buffers and are reused unchanged in stage 2. The affine is undone before every loss and metric and before insertion into the model; the loss stays raw MSE. The Mecklenburg reproduction keeps library defaults." | Init scales differ widely by family and target scale differs by block, so one learning-rate grid would mean different things for each. The loss is unchanged. |
| D13 | "Within-family selection averages S1-val FVU over blocks 0, 6 and 11 and three seeds. The KAN carried into stage 2 is the best-ranked family with per-edge learnable functions (B-spline, RBF, Chebyshev, bottleneck). GR-KAN is ranked and reported, labelled 'MLP with learnable group-rational activations', and is not eligible for the KAN slot." | GR-KAN differs from an MLP by fewer than 100 parameters. If it won the KAN slot, RQ3's student-type factor would compare two nearly identical networks. This departs from the proposal's unrestricted "best KAN" rule, so it gets a row in protocol section K, and the unrestricted winner is also reported. |

## 8. Disagreements and resolutions (⚖)

| Point | Fable | Astra | v0.2 |
|---|---|---|---|
| Hidden LayerNorm for B-spline and Chebyshev | Add, so normalisation is equal across families | No extra LayerNorm; log occupancy | **Add.** Otherwise "RBF beats B-spline" mixes up the basis with FastKAN's built-in normalisation, which is the Mecklenburg observation the selection step exists to explain. The normalisation is comparable, not identical: FastKAN normalises only its RBF branch. |
| Chebyshev stability | Clamp to [−7, 7], fp32 | Polynomial recurrence | **Recurrence.** It's exact, cheaper and removes the singular gradient; no clamp needed. |
| GR-KAN structural axis | Fixed groups = 8; vary the second activation's init | Groups 4 / 8 / 16; gelu init | **Fable.** Groups change fewer than 100 parameters, and the gelu init is unfaithful under the kernel. |
| Output scaling (D8) | Predict normalised targets; loss stays raw MSE | Raw targets, inputs only standardised | **Fable,** because the loss stays raw MSE; this only changes how the output layer is parameterised. Up for vote. |
| Chebyshev degree 0 | Flagged the redundancy, no edit proposed | Formula correct, no edit | **Fold into a bias,** applying the same redundancy rule as efficient-kan's scaler. Up for vote. |

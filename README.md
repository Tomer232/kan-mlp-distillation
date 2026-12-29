# When does an end-to-end loss help distil transformer MLP blocks into KANs?

MSc final project by Tomer Karmazin, Afeka Tel Aviv Academic College of Engineering (Intelligent Systems). Supervisor: Dr. Sharon Yalov-Handzel.

Official title: *Revisiting KAN-Based Knowledge Distillation for Transformer Language Models*.

**Status (29 December 2026):** the proposal is approved. The week-1 pipeline for GPT-2 small exists: OpenWebText pools and teacher activation pairs ([`docs/pipeline.md`](docs/pipeline.md)). It passes its offline tests on the laptop CPU. It has not yet run on the VM GPU, and no experimental results exist. Its data choices are proposed in [`docs/data-addendum.md`](docs/data-addendum.md) and await council sign-off before any production build.

## The project in one minute

Most parameters of a transformer language model sit in its MLP (feed-forward) blocks: about 63% in GPT-2 XL and about 46% in GPT-2 small. This project replaces a pretrained MLP block with a smaller *student* network, either a smaller MLP or a Kolmogorov-Arnold Network (KAN), trained to imitate the original block.

An analogy: swapping a part in a running engine. You can machine the new part until its measurements match the old one (layer-wise MSE), or fit it and tune it until the whole engine runs the same (end-to-end KL loss). If the engine runs better after tuning, was it the tuning method, or just the extra hours in the workshop? Separating those two is the core of this project.

### Main research question

> Under which conditions, if any, does adding an end-to-end loss, based on the model's next-token distribution, improve the distillation of a pretrained transformer MLP block into a smaller KAN or MLP student, beyond the effect of the extra training it involves?

| | Sub-question | Hypothesis |
|---|---|---|
| **RQ1** | How much of the gain comes from the KL term itself, and how much from the extra steps and compute? | H1: part of the gain disappears once the training budget is matched. |
| **RQ2** | How does the effect depend on the KL weight α? | H2: an intermediate α works best. |
| **RQ3** | How does it depend on student type and size, block depth, number of blocks replaced, and teacher size and family? | H3: KL helps mainly in early blocks, at small budgets, and when several blocks are replaced. No strong prior on model size. |

The starting point is Mecklenburg (2024), who distilled GPT-2 MLP blocks into KANs using layer-wise MSE only. On the first block, a smaller MLP beat the KAN at every parameter budget tested.

## Method

![Experimental pipeline](figures/pipeline.png)

1. **Extract activations.** Run OpenWebText through the frozen teacher and save each studied MLP block's input and output per token, using PyTorch forward hooks. Up to 500,000 pairs per layer, split 90/10 into training and validation.
2. **Stage 1, offline.** Train students on those pairs with MSE at 25%, 50% and 100% of the original block's parameters. Students: smaller MLPs; KANs with B-spline, Gaussian RBF, Chebyshev and rational bases; and a bottleneck KAN. The best MLP and best KAN at each budget move on. This is a preliminary selection step, not a research question.
3. **Stage 2, in the model.** Put the student inside the frozen model and train only its weights on new text with the combined loss below.
4. **Evaluate** quality and cost.

### Loss

```text
L(α) = (1 − α) · MSE(h_s, h_t) / m0  +  α · KL(p_t ‖ p_s) / k0
```

- `h_s`, `h_t`: outputs of the student and the original block.
- `p_s`, `p_t`: next-token distributions of the modified and original model.
- `m0`, `k0`: each term's value at the start of stage 2, averaged over the first 100 batches, so both terms start near 1.
- KL is in the forward direction at temperature 1.
- α ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}. Run the coarse grid {0, 0.25, 0.5, 0.75, 1} first, then refine around the best value. Choose α on the validation split, never on test sets.

### Ablation arms

All arms start from the same stage-1 checkpoint.

| Arm | Stage 2 loss | Budget | Isolates |
|---|---|---|---|
| A0 | none | none | Reference: the stage-1 student |
| A1 | MSE (α = 0) | Same steps and text as A3 | Extra training without KL |
| A2 | MSE (α = 0) | More steps, until total training FLOPs equal A3 | Extra compute without KL |
| A3 | Combined (0 < α < 1) | Reference budget | KL together with MSE |
| A4 | KL only (α = 1) | Same steps and text as A3 | KL without the layer-wise signal |

`A3 − A0 = (A1 − A0) + (A3 − A1)`, that is, total gain = extra training + KL effect. **KL counts as helping only if A3 beats both A1 and A2**, using a paired bootstrap test.

### Models, data and metrics

- **Teachers:** GPT-2 small for development and the full grid. Scaling goes to GPT-2 medium and Pythia 160M and 410M first, then GPT-2 large and Pythia 1B if time allows. GPT-2 XL only if compute allows.
- **Condition grid:** student type × budget (25%, 50%) × depth (first, middle, last) × blocks replaced (one, several).
- **Quality:** block MSE; WikiText-103 perplexity; KL and top-1 agreement with the original model; LAMBADA accuracy; CNN/DailyMail ROUGE; WMT-14 FR-EN BLEU.
- **Cost:** parameters, FLOPs per token, memory (FP32, FP16 and peak GPU), latency and throughput (GPU and CPU, batch sizes 1 and 32), and training cost.

## Repository layout

```text
README.md                    Start here
AGENTS.md                    Council rule for every decision (read first)
docs/
  protocol.md                Experimental protocol (council-signed)
  students.md                Student families and width table
  data-addendum.md           Proposed D4–D6 implementation choices (not yet signed)
  pipeline.md                Week-1 pipeline: how to run, tests, D33 status, limitations
src/kmd/                     Pipeline code: pools, packing, teacher hooks, extraction, references
scripts/                     Command-line entry points (prepare, extract, verify, checks, smoke)
tests/                       Offline tests (synthetic data, tiny GPT-2; real GPT-2 if cached)
requirements.txt             Environment lock (VM CUDA stack; Windows CPU torch for the laptop)
pyproject.toml               Package metadata and pytest settings
figures/pipeline.png         Pipeline figure from the proposal
proposal/
  proposal-v6.pdf            Approved proposal (authoritative)
  proposal-v6.docx           Editable source
  proposal-v6.md             Markdown conversion, easiest for agents to read
  archive/                   Earlier drafts, v1 to v5. Superseded; history only
```

## Notes for agents

- Read this file, then [`proposal/proposal-v6.md`](proposal/proposal-v6.md). If they disagree, the [PDF](proposal/proposal-v6.pdf) wins.
- Follow [`AGENTS.md`](AGENTS.md) for decisions. For the code, start with [`docs/pipeline.md`](docs/pipeline.md).
- On the Afeka VM, code runs from read-only bridge snapshots: always `python -I -B`, and outputs go to `~/kan-mlp-distillation/data/`.
- Do not take facts or research questions from `proposal/archive/`. Early drafts ask different questions, and some of their claims were corrected later.
- Code is in Python, with PyTorch and Hugging Face models. Use existing KAN implementations where possible, such as efficient-kan and FastKAN.
- Keep comparisons fair: same data, optimizer, schedule, hyperparameter search budget and three seeds for every arm. Compare KANs with MLPs at equal parameters **and** at equal FLOPs, because the two do not move together.
- Measure latency; do not infer it from FLOPs.
- In A1 and A2, compute the MSE inside the model, on the inputs the student sees there. Otherwise A1 and A3 differ in more than the loss.
- Do not commit activation data or checkpoints. Activation pairs are about 1.5 GB per layer for GPT-2 small in 16-bit.
- Report negative results as they are. "KL does not help here" is a valid finding.

## Timeline

| Period | Milestone |
|---|---|
| Dec 2026 | Activation-extraction pipeline (**code and offline tests done; VM smoke run and data sign-off next**) |
| Jan 2027 | Reproduce Mecklenburg's baseline on GPT-2 small |
| Feb to Mar 2027 | Student selection |
| **1 Apr 2027** | **Progress report due** |
| Apr to mid-May 2027 | Main ablation on GPT-2 small |
| Mid-May to Jun 2027 | Scaling step |
| Jul to Aug 2027 | Writing and final presentation |
| **31 Aug 2027** | **Final thesis due** |

## Key papers

The papers are linked rather than copied here, because their copyright belongs to others. The full list of 17 references is in the proposal.

- Mecklenburg (2024), [KAN-based distillation in language modeling](https://web.stanford.edu/class/cs224n/final-reports/256726249.pdf). The study this project builds on; read it first.
- Fang et al. (2025), [Knowledge distillation and dataset distillation of large language models](https://arxiv.org/abs/2504.14772).
- Mansourian et al. (2025), [A comprehensive survey on knowledge distillation](https://arxiv.org/abs/2503.12067).
- Faroughi et al. (2026), [Kolmogorov-Arnold networks for data-driven, physics-informed, and deep-operator learning](https://www.sciencedirect.com/science/article/pii/S0893608026002534).
- Zhang et al. (2025), [Kolmogorov-Arnold Fourier networks](https://arxiv.org/abs/2502.06018). KAN-type layers in GPT-2 small.
- Alves & Vicente (2026), [Kolmogorov-Arnold networks for small language models](https://arxiv.org/abs/2607.15525).

<!-- Converted from proposal-v6.docx for easy reading. The PDF is the authoritative version. -->

Afeka Tel Aviv Academic College of Engineering

School of Software Engineering: Intelligent Systems

**Revisiting KAN-Based Knowledge Distillation**

**for Transformer Language Models**

<span dir="rtl">בחינה מחודשת של זיקוק ידע מבוסס רשתות קולמוגורוב-ארנולד במודלי שפה מבוססי טרנספורמר</span>

**Final Project Proposal**

> **Student name:** Tomer Karmazin
>
> **Supervisor:** Dr. Sharon Yalov-Handzel
>
> **Advisor:**
>
> **Date:** 23.12.2026

## 1. Introduction

Most of the parameters of a transformer language model are not in its attention layers. The feed-forward MLP blocks hold the largest share. In GPT-2 XL they make up about 63% of the model, roughly 983M of the 1.5B parameters (Mecklenburg, 2024). In GPT-2 small, where the embeddings take up more of the model, I calculate a share of about 46%. Any method that can make these blocks smaller without hurting the model's output would reduce memory use and inference cost, and make it possible to run the model on cheaper hardware.

Knowledge distillation is one of the most common ways to do this. A small student network is trained to imitate a larger teacher, either by matching the teacher's output distribution (Hinton et al., 2015) or by matching its intermediate representations (Mansourian et al., 2025). Often the student has the same kind of architecture as the teacher and is simply smaller. Another option is to change the building block itself.

Kolmogorov-Arnold Networks (KANs), proposed by Liu et al. (2024), are one candidate for such a block. Instead of fixed activation functions on the neurons, a KAN learns a separate one-dimensional function on every connection, usually built from splines or other basis functions. On scientific and low-dimensional problems KANs have often reached the accuracy of MLPs with far fewer parameters (Faroughi et al., 2026). This leads to a natural question: can a KAN take the place of a transformer's MLP block while being much smaller?

The only detailed attempt that I found to answer this question by distilling the MLP blocks of a pretrained language model is a Stanford CS224N project by Mecklenburg (2024). He replaced single MLP blocks in GPT-2 with KANs trained to reproduce the original block, and found that on the first block a smaller ordinary MLP did better at every parameter budget he tested. Still, a few details in that study suggest the question is not settled. First, the gap between KANs and MLPs was much smaller on GPT-2 small than on GPT-2 XL, which hints that the high input dimension is part of the problem. Second, the results depended strongly on the KAN implementation: KANs with B-spline functions were about ten times worse until he switched to Gaussian radial basis functions. Third, the students were trained only with a layer-wise mean squared error (MSE), and the paper's own downstream results show that this loss says little about how the model behaves once the student is plugged in.

In this project I want to revisit KAN-based distillation with a focus on the third point, the training objective. The main question is not only whether an end-to-end loss helps, but under which conditions it does, and whether its effect can be told apart from the effect of simply training for longer. The first two points, the basis function and the input dimension, are used to build the strongest possible students before this question is studied.

## 2. Literature Review

### 2.1 Knowledge distillation

Hinton et al. (2015) described distillation as training a student on the softened output probabilities of a teacher, so that the student learns not only the right answer but also how the teacher ranks the other options. The field has grown a lot since then. In a recent survey, Mansourian et al. (2025) group the methods by the kind of knowledge being transferred: logit-based methods use the teacher's outputs, feature-based methods match intermediate activations, and similarity-based methods match relations between samples or layers. Training a new block on the inputs and outputs of an existing MLP block is a form of feature-based distillation.

For large language models in particular, Fang et al. (2025) review both knowledge distillation and dataset distillation. Two of the open problems they describe are relevant to this work: keeping the abilities of the full model after it is compressed, and distilling between a teacher and a student that have different architectures. A KAN trained to replace an MLP is an example of the second problem, and whether the model still works afterwards is exactly the first one.

### 2.2 Kolmogorov-Arnold Networks

KANs are based on the Kolmogorov-Arnold representation theorem, which says that a continuous function of several variables can be written as a composition of sums of functions of one variable (Liu et al., 2024). In practice, every connection in a KAN has its own small learnable function, and the nodes only add up their inputs. The original paper used B-splines and reported very good parameter efficiency. The authors also noted that training was about ten times slower than for a comparable MLP, and that it was not clear how KANs would handle complex, high-dimensional data such as natural language.

Faroughi et al. (2026) review the KAN literature in scientific machine learning. Their review shows how many basis functions are now in use, including B-splines, Chebyshev and Jacobi polynomials, radial basis functions and wavelets, and that this choice affects both accuracy and cost. They also mention transformer models in which the MLP layers are replaced by KAN layers, for example in medical image classification, and cite the Kolmogorov-Arnold Transformer (Yang & Wang, 2024). They list computational efficiency and sensitivity to hyperparameters among the main open problems. None of the studies they review deal with language models.

### 2.3 KAN-based distillation in language models

Two recent studies put KAN-type layers in place of the MLP blocks of a language model, although neither describes distilling an existing block. Zhang et al. (2025) did this in GPT-2 small. A standard KAN trained very poorly even though the model became about four times larger (478M parameters against 117M), while their Fourier-based variant reached a slightly lower perplexity than the MLP with somewhat more parameters (128M). Alves and Vicente (2026) trained small language models with several KAN variants and found no consistent advantage over strong MLP baselines in quality or latency. They also found that KAN-type blocks can run several times slower than an MLP block at nearly the same FLOPs. Both studies support comparing several basis functions, and the second shows why latency has to be measured and not only estimated from FLOPs.

The study closest to this proposal is Mecklenburg (2024). He ran GPT-2 XL on text from BookCorpus, saved the input and output of a chosen MLP block for every token, and trained KANs and smaller MLPs on these pairs with an MSE loss. Each trained student was then put back into the model instead of the original block and tested on LAMBADA, CNN/DailyMail and WMT-14.

On the first layer, both KANs and MLPs reached an MSE of about 0.01, compared with 0.381 for a copy of the original weights with added noise, so KANs are clearly able to learn the function. However, for every parameter budget between about 2.5M and 20M, the MLP was better. On GPT-2 small, whose hidden size is 768 instead of 1600, the gap was much smaller and almost disappeared at the larger budgets. When he fixed the budget at the full size of the block and varied its depth in GPT-2 XL, the picture was mixed: the MLP was better at some depths and the KAN at others. In the downstream tests, replacing the first block badly hurt summarisation and translation for both kinds of student, while replacing the last block hardly changed the results even though its MSE was much higher. The author concluded that KANs are a poor choice for this type of distillation, and suggested testing larger models and other setups. Table 1 summarises the main observations and the question each of them leaves open.

| **Observation in Mecklenburg (2024)**                                  | **Open question**                                                                                                     |
|------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| KANs and MLPs both reach MSE of about 0.01 on layer 0                  | Does this also hold for other KAN types, not only FastKAN?                                                            |
| A smaller MLP beats a KAN at every parameter budget tested on layer 0  | Can a KAN designed for high-dimensional input close the gap?                                                          |
| The gap is much smaller on GPT-2 small (d = 768) than on XL (d = 1600) | Is the input dimension the main cause?                                                                                |
| B-spline KANs were about ten times worse than RBF KANs                 | Which basis function suits transformer MLPs best?                                                                     |
| Low MSE did not mean good downstream results                           | Under which conditions does an end-to-end loss help, and is any gain due to the loss itself or to the extra training? |

Table 1. Main findings of Mecklenburg (2024) and the questions they leave open.

## 3. Research Statement

### 3.1 Research question

The main question of this work is:

> *Under which conditions, if any, does adding an end-to-end loss, based on the model's next-token distribution, improve the distillation of a pretrained transformer MLP block into a smaller KAN or MLP student, beyond the effect of the extra training it involves?*

To answer it, I will look at three more specific questions:

**RQ1** How much of the change in performance after fine-tuning with the combined loss comes from the KL term itself, and how much from the extra training steps and compute that it adds?

**RQ2** How does the effect depend on the weight given to the KL term relative to the layer-wise MSE?

**RQ3** How does the effect depend on the student (KAN or MLP, and its size), the depth of the replaced block, the number of blocks replaced at once, and the size and family of the teacher model?

These questions need good students to start from. Mecklenburg (2024) found that the KAN results depended strongly on the basis function, and that the gap to the MLP was smaller when the input dimension was lower. A preliminary step therefore selects the students: KANs with different basis functions and a low-dimensional (bottleneck) KAN are compared with MLPs at the same number of parameters and at the same FLOPs, and the best student of each type is carried forward. The results of this step will be reported, but it serves the main question and is not a research question of its own.

My working hypotheses are that part of the gain from the combined loss will disappear once the training budget is matched, so that the effect of the KL term alone will be smaller than a naive comparison suggests (H1); that an intermediate weight will work best, because MSE alone ignores the rest of the model while KL alone gives a single block only a weak and indirect signal (H2); and that the KL term will help mainly where layer-wise MSE is a poor guide to the behaviour of the full model: in early blocks, where Mecklenburg (2024) saw low MSE together with large downstream damage, at small parameter budgets, and when several blocks are replaced at once so that their errors add up (H3). I do not have a strong prior on how the effect changes with model size, which is one reason for the scaling step. If these hypotheses turn out to be wrong, a careful description of when an end-to-end loss does not help is still a useful result, since the current evidence comes from a single course project.

### 3.2 Methodology

*Teacher models.* I will use GPT-2 small (Radford et al., 2019; 124M parameters, 12 layers, hidden size 768) for development and for the full set of experiments. For the scaling step (RQ3) I will repeat the main conditions on GPT-2 medium (355M parameters, hidden size 1024) and GPT-2 large (774M parameters, hidden size 1280), and on a second model family, Pythia (Biderman et al., 2023), at 160M, 410M and 1B parameters (hidden sizes 768, 1024 and 2048). The Pythia models were all trained on the same data in the same order, so differences between them come mainly from size, and a second family shows whether the results are specific to GPT-2. Given enough compute, I will also repeat the main comparison on GPT-2 XL, so that the results can be compared directly with Mecklenburg (2024).

*Activation data.* For each block I study, I will run text through the frozen teacher and use PyTorch forward hooks to save the input and output of the block for every token, in the same way as Mecklenburg (2024). Because the MLP processes each token on its own, every token becomes a separate training example.

*Student selection.* For each parameter budget (25%, 50% and 100% of the original block) I will train the following students with MSE: an MLP with a smaller hidden layer, which is the main baseline; KANs with B-spline, Gaussian RBF, Chebyshev and rational basis functions; and a low-dimensional (bottleneck) KAN that projects the input down to r dimensions, applies a KAN there and projects the result back up. As in the original study, a copy of the original block with Gaussian noise added to its weights will serve as a reference point. I will use existing open-source KAN implementations where possible, such as efficient-kan and FastKAN (Li, 2024). The best MLP and the best KAN at each budget are carried forward to the main experiments.

*Training.* Training has two stages. In stage 1, each student is trained offline on the activation pairs with MSE, as in Mecklenburg (2024), until the validation MSE stops improving. In stage 2, the selected students are placed inside the frozen model and trained further on new text from OpenWebText with a combined loss,

L(α) = (1 − α) · MSE(h<sub>s</sub>, h<sub>t</sub>) / m<sub>0</sub> + α · KL(p<sub>t</sub> ‖ p<sub>s</sub>) / k<sub>0</sub>

where h are the outputs of the student and original block, p are the next-token distributions of the original and modified model, and α ∈ \[0, 1\] sets the share of each term. Only the student's weights are updated. The two terms have very different scales, and the scale of the MSE also changes from layer to layer, so a raw weight on the KL term would mean something different in every experiment. I will therefore divide each term by its value at the start of stage 2 (m₀ and k₀, averaged over the first 100 batches), so that both terms start close to 1 and α can be read directly as the relative weight of the end-to-end term. This follows the usual weighted form of the distillation loss, in which a single coefficient balances the distillation term against the second term (Hinton et al., 2015; Fang et al., 2025). The KL is computed at temperature 1, since the goal is to keep the model's actual output distribution, and in the forward direction, as in standard distillation.

*Choice of α.* I will not fix α in advance, because it is likely to decide the result. Instead it is treated as a hyperparameter and swept over α ∈ {0, 0.1, 0.25, 0.5, 0.75, 0.9, 1}. The two ends of the range are themselves control conditions: α = 0 continues training with MSE only, and α = 1 uses the end-to-end loss only. For every run I will log the gradient norm of each term, to check that the normalisation keeps both terms active. The best α for each condition will be chosen on a held-out validation split of OpenWebText, never on the test sets. To keep the comparison fair, every student type will get the same hyperparameter search budget, starting from the settings reported by Mecklenburg (2024). Figure 1 shows the full process.

![Experimental pipeline](../figures/pipeline.png)

Figure 1. Experimental pipeline. The dashed arrow is stage 2, the in-model fine-tuning with the combined loss and its control runs.

### 3.3 Ablation design

If the students trained in stage 2 do better than the stage-1 students, the improvement can come from two different sources: from the new end-to-end term, or simply from the extra training, since stage 2 adds more steps, new text and more compute. A direct comparison between a stage-1 student and a stage-2 student mixes the two. To separate them, every stage-2 condition will be compared with control runs that get the same training budget but no KL term. Table 2 lists the arms of the ablation.

| **Arm**                  | **Stage 2 loss**    | **Training budget in stage 2**                           | **What it isolates**                                |
|--------------------------|---------------------|----------------------------------------------------------|-----------------------------------------------------|
| A0: Stage 1 only         | None                | None                                                     | Reference point: the MSE-trained student as it is   |
| A1: MSE, step-matched    | α = 0               | Same steps and same text as A3                           | Effect of extra training without the KL term        |
| A2: MSE, compute-matched | α = 0               | More steps, until total training FLOPs equal those of A3 | Effect of extra compute without the KL term         |
| A3: Combined loss        | 0 \< α \< 1 (swept) | Reference budget                                         | Effect of the KL term together with MSE             |
| A4: KL only              | α = 1               | Same steps and same text as A3                           | Effect of the KL term without the layer-wise signal |

Table 2. Arms of the ablation (RQ1). All arms start from the same stage-1 checkpoint.

Two kinds of matching are needed, because a training step with the KL term costs more than a step with MSE alone: it runs the whole model forward and back-propagates through every layer above the student. A1 matches the number of updates and the text seen, and A2 matches the total training FLOPs, measured with the PyTorch FLOP counter, so the MSE-only student gets more steps. All arms start from the same stage-1 checkpoint and use the same text, optimizer, learning-rate schedule, hyperparameter search budget and three random seeds. In A1 and A2 the MSE is computed inside the model, on the same inputs the student sees there, so that the only difference between A1 and A3 is the loss. With these arms, the total gain of the combined loss splits into two parts:

(A3 − A0) = (A1 − A0) + (A3 − A1)

*total gain = effect of extra training + effect of the KL term*

I will say that the KL term helps only if A3 is better than both A1 and A2, with a paired bootstrap test over the evaluation sets. I will also continue A1 until its validation loss stops improving, to see whether more MSE training alone eventually reaches A3. Mecklenburg (2024) found that the MSE of his students reached a plateau after about 50 epochs, which suggests that such a ceiling exists.

*Conditions.* To answer RQ2 and RQ3, the ablation is repeated over a grid of factors: student type (the best MLP and the best KAN from the selection step), parameter budget (25% and 50% of the original block), depth of the replaced block (first, middle and last) and number of blocks replaced (one or several). For every cell of the grid I will report the effect of the KL term (A3 − A1) with a confidence interval, together with the best α. The result is therefore a map of where the end-to-end loss helps and by how much, and not a single yes or no answer. The full grid is run on GPT-2 small, and the α sweep is first run on a coarse grid (0, 0.25, 0.5, 0.75, 1) and refined only around the best value.

*Scaling.* The most informative cells of the grid, those where the KL term helps most and least on GPT-2 small, are then repeated on GPT-2 medium and large and on Pythia 160M, 410M and 1B, with all five arms and with the best α from GPT-2 small and its two neighbours on the grid. This shows whether the effect of the KL term grows, shrinks or stays the same as the teacher gets larger, and whether it carries over to a second model family. For the 1B model, the KL term needs gradients through the whole model, so I will use mixed precision and gradient checkpointing. Since only the student's weights are updated, the memory needed for optimizer states stays small. The scaling step depends on the compute available: GPT-2 medium and Pythia 160M and 410M come first, and GPT-2 large and Pythia 1B will be run if time allows.

### 3.4 Evaluation

I will measure quality at three levels. At the block level, I will compute the MSE between the outputs of the student and of the original block on held-out tokens. At the model level, I will measure perplexity on the WikiText-103 test set after the block is replaced, as well as the KL divergence and the top-1 agreement between the next-token distributions of the original and the modified model on held-out text. At the task level, I will use LAMBADA accuracy, ROUGE on CNN/DailyMail and BLEU on WMT-14 French-English, the same three tasks as in the earlier study. That study used only 100 to 500 test examples per task, so its absolute scores are not directly comparable with scores on the full test sets.

Quality alone does not show whether a student is worth using, so I will also measure its cost. Table 3 lists the efficiency metrics. Each one is reported both for the replaced block and for the whole model.

| **Metric**                       | **How it is measured**                                                                                          | **Why it matters**                                                                                  |
|----------------------------------|-----------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| Parameter count                  | Trainable parameters of the student and of the whole model                                                      | Main budget axis; direct comparison with Mecklenburg (2024)                                         |
| FLOPs per token                  | Analytical count, checked with the PyTorch FLOP counter; includes the evaluation of the basis functions in KANs | A KAN with the same number of parameters can need many more operations (Faroughi et al., 2026)      |
| Model size in memory             | Size of the weights in MB at FP32 and FP16; peak GPU memory during inference                                    | Saving memory is the main reason to compress the MLP blocks                                         |
| Inference latency and throughput | Median time per token over repeated runs after warm-up, at batch size 1 and 32, on GPU and on CPU               | KAN operations map less well to GPU hardware than matrix products (Faroughi et al., 2026)           |
| Training cost                    | GPU-hours, training FLOPs and peak training memory for each stage                                               | Needed for the compute-matched controls in Section 3.3; KANs are slower to train (Liu et al., 2024) |

Table 3. Efficiency metrics reported for every student.

For KANs, parameter count and FLOPs do not move together. A KAN layer evaluates several basis functions on every connection, so two students with the same number of parameters can differ a lot in compute. Faroughi et al. (2026) note that conventional KANs can need a very large number of FLOPs, and describe a variant that cut FLOPs by about three orders of magnitude while keeping a parameter count comparable to an MLP. For this reason, in the student-selection step the comparison will be made twice: between a KAN and an MLP with the same number of parameters, and between a KAN and an MLP with the same FLOPs per token. I will present the results as Pareto fronts of perplexity against parameter count, FLOPs, memory and latency for each student type, so that a student only counts as better if it is not worse on cost. Each configuration will be run with three random seeds, and differences in perplexity will be checked with a paired bootstrap test. All timings will be measured on the same hardware and software versions, which will be reported.

### 3.5 Expected contribution

The expected contribution is a controlled and reproducible study of when an end-to-end loss helps to compress transformer MLP blocks into students of a different architecture, a problem that, as far as I could find, has so far been studied for language models mainly with one KAN variant (FastKAN) and with one loss function. More specifically, I expect this work to:

1.  identify the conditions under which an end-to-end loss helps when the teacher and student have different architectures, one of the open problems raised by Fang et al. (2025);

2.  separate the effect of the KL term from the effect of extra training, and give practical guidance on how to weight it against the layer-wise loss;

3.  show whether these findings hold across model sizes up to about 1B parameters and across two model families;

4.  compare KAN designs with MLP students at equal parameters and at equal FLOPs, and report the full cost of each student in memory and latency, not only in parameters;

5.  provide open code for extracting activations, training students and swapping them into Hugging Face models.

The main practical risk is that KANs are slow to train, about ten times slower than MLPs according to Liu et al. (2024). The ablations also multiply the number of training runs, and the KL term is more expensive on larger models. To manage this I will use the faster implementations, run the full grid only on GPT-2 small, use a coarse-to-fine sweep of α, and limit the scaling step to the most informative conditions.

## 4. Data Description

The project does not need any labelled or private data. All text comes from public datasets, and the main training data is generated from the teacher model itself. Table 4 lists the datasets.

| **Dataset**                            | **Size**                                                                                                                                      | **Content**                                                                                     | **Use**                                                              |
|----------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| OpenWebText (Gokaslan & Cohen, 2019)   | Up to 500,000 tokens sampled per studied layer                                                                                                | English web text; an open copy of the data GPT-2 was trained on                                 | Input text for creating activation pairs and for stage-2 fine-tuning |
| Activation pairs (generated)           | Up to 500,000 pairs per layer; about 1.5 GB per layer for GPT-2 small in 16-bit (own calculation: 500,000 × 2 vectors × 768 values × 2 bytes) | Each pair is an input vector and an output vector of length 768 to 2048, depending on the model | Training (90%) and validation (10%) of the students                  |
| WikiText-103 (Merity et al., 2016)     | Test set, 245,569 tokens                                                                                                                      | Wikipedia articles                                                                              | Perplexity                                                           |
| LAMBADA (Paperno et al., 2016)         | Test set, 5,153 passages                                                                                                                      | Passages where the last word can only be guessed from the wider context                         | Accuracy                                                             |
| CNN/DailyMail (Nallapati et al., 2016) | Test set, 11,490 articles (version 3.0.0)                                                                                                     | News articles with reference summaries                                                          | ROUGE                                                                |
| WMT-14 FR-EN (Bojar et al., 2014)      | newstest2014, 3,003 sentence pairs                                                                                                            | French sentences with English reference translations                                            | BLEU                                                                 |

Table 4. Datasets used in the project.

I chose OpenWebText instead of BookCorpus, which was used in the earlier study, for two reasons: Mecklenburg (2024) noted that BookCorpus is biased toward short text sequences, and OpenWebText is closer to the data GPT-2 was originally trained on.

I will use the same text for the Pythia models. Pythia was trained on the Pile, which includes a newer version of OpenWebText, so this text is also close to its training data.

## 5. Work Plan

Table 5 shows the planned milestones. The exact dates for the progress report and the final report will follow the personal schedule I receive from the program coordinator.

| **\#** | **Milestone**                                                                           | **Period**          | **Output**                                                                                 |
|--------|-----------------------------------------------------------------------------------------|---------------------|--------------------------------------------------------------------------------------------|
| 1      | Literature review and setup of the activation extraction pipeline                       | Dec 2026            | Approved proposal; working extraction code                                                 |
| 2      | Reproduce the baseline of Mecklenburg (2024) on GPT-2 small                             | Jan 2027            | MLP vs. FastKAN results comparable to the original study                                   |
| 3      | Student selection: basis function and bottleneck experiments                            | Feb to Mar 2027     | Selected KAN and MLP students; quality vs. parameter and FLOP curves; progress report      |
| 4      | Main ablation on GPT-2 small (RQ1 to RQ3): α sweep, matched controls and condition grid | Apr to mid-May 2027 | Map of the conditions where the KL term helps, separated from the effect of extra training |
| 5      | Scaling step (RQ3): GPT-2 medium and large, Pythia 160M to 1B                           | Mid-May to Jun 2027 | Effect of the KL term across model sizes and two model families                            |
| 6      | Writing and final presentation                                                          | Jul to Aug 2027     | Final report, code release, final presentation                                             |

Table 5. Milestones and expected outputs.

## References

Alves, F., & Vicente, R. (2026). *Kolmogorov-Arnold networks for small language models* (arXiv:2607.15525). arXiv. https://arxiv.org/abs/2607.15525

Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O’Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). Pythia: A suite for analyzing large language models across training and scaling. In *Proceedings of the 40th International Conference on Machine Learning* (pp. 2397–2430). PMLR.

Bojar, O., Buck, C., Federmann, C., Haddow, B., Koehn, P., Leveling, J., Monz, C., Pecina, P., Post, M., Saint-Amand, H., Soricut, R., Specia, L., & Tamchyna, A. (2014). Findings of the 2014 Workshop on Statistical Machine Translation. In *Proceedings of the Ninth Workshop on Statistical Machine Translation* (pp. 12–58). Association for Computational Linguistics.

Fang, L., Yu, X., Cai, J., Chen, Y., Wu, S., Liu, Z., Yang, Z., Lu, H., Gong, X., Liu, Y., Ma, T., Ruan, W., Abbasi, A., Zhang, J., Wang, T., Latif, E., You, W., Jiang, H., Liu, W., … Ma, P. (2025). *Knowledge distillation and dataset distillation of large language models: Emerging trends, challenges, and future directions* (arXiv:2504.14772). arXiv. https://arxiv.org/abs/2504.14772

Faroughi, S. A., Mostajeran, F., Hamed Mashhadzadeh, A., & Faroughi, S. (2026). Kolmogorov-Arnold networks for data-driven, physics-informed, and deep-operator learning: A review, synthesis, and new analysis. *Neural Networks, 200*, Article 108791. https://www.sciencedirect.com/science/article/pii/S0893608026002534

Gokaslan, A., & Cohen, V. (2019). *OpenWebText corpus*. http://Skylion007.github.io/OpenWebTextCorpus

Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the knowledge in a neural network* (arXiv:1503.02531). arXiv.

Li, Z. (2024). *Kolmogorov-Arnold networks are radial basis function networks* (arXiv:2405.06721). arXiv.

Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., & Tegmark, M. (2024). *KAN: Kolmogorov-Arnold networks* (arXiv:2404.19756). arXiv.

Mansourian, A. M., Ahmadi, R., Ghafouri, M., Babaei, A. M., Golezani, E. B., Ghamchi, Z. Y., Ramezanian, V., Taherian, A., Dinashi, K., Miri, A., & Kasaei, S. (2025). A comprehensive survey on knowledge distillation. *Transactions on Machine Learning Research*. https://arxiv.org/abs/2503.12067

Mecklenburg, N. (2024). *KAN-based distillation in language modeling* \[Course project report, CS224N\]. Stanford University. https://web.stanford.edu/class/cs224n/final-reports/256726249.pdf

Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models* (arXiv:1609.07843). arXiv.

Nallapati, R., Zhou, B., dos Santos, C., Gulcehre, C., & Xiang, B. (2016). Abstractive text summarization using sequence-to-sequence RNNs and beyond. In *Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning* (pp. 280–290).

Paperno, D., Kruszewski, G., Lazaridou, A., Pham, N. Q., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). The LAMBADA dataset: Word prediction requiring a broad discourse context. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics* (pp. 1525–1534).

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI.

Yang, X., & Wang, X. (2024). *Kolmogorov-Arnold Transformer* (arXiv:2409.10594). arXiv.

Zhang, J., Fan, Y., Cai, K., Wang, K., & Wang, W. (2025). *Kolmogorov-Arnold Fourier networks* (arXiv:2502.06018). arXiv. https://arxiv.org/abs/2502.06018

"""D33 item 7: evaluator coverage and agreement with independent references.

D25 windowing, per article, context reset per article:

* every window is BOS + up to ``window - 1`` article tokens;
* window k starts at article token ``k * stride``;
* window 0 scores all its targets (BOS predicts token 0); each later window
  scores only targets not scored before (its last ``stride`` new tokens);
* every article token is scored exactly once;
* corpus NLL = total NLL / total scored tokens (token-weighted).

References used by the checks, each derived separately:

* :func:`brute_force_article_nll` -- for each target j it computes the scoring
  window index in closed form and runs the causal model on just
  ``BOS + tokens[start:j]``. Shares no loop with :func:`strided_windows`.
* :func:`hf_strided_nll` -- a transcription of the Hugging Face "perplexity of
  fixed-length models" recipe (labels = -100 outside the target span, loss x
  (valid - batch) tokens). It does not re-insert BOS in later windows and it
  weights later windows by one token too few, so it agrees with D25 exactly
  only when the article fits in one window. On real data D33 asks for
  agreement within a tolerance; that comparison needs GPT-2 and S2-val and is
  not done here.
* :func:`lambada_correct_greedy_decode` -- autoregressive greedy decoding,
  against the teacher-forced all-tokens check in
  :func:`lambada_correct_teacher_forced` (the lm-evaluation-harness rule).

The model interface is ``model(input_ids[1, T]) -> logits[1, T, V]``.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn.functional as F

LogitsFn = Callable[[torch.Tensor], torch.Tensor]


def strided_windows(n_tokens: int, window: int = 1024, stride: int = 512) -> list[tuple[int, int, int]]:
    """D25 windows as (ctx_start, ctx_end, score_start) in article-token indices.

    The window's input is ``[BOS] + tokens[ctx_start:ctx_end]`` and it scores
    targets ``tokens[score_start:ctx_end]``.
    """
    span = window - 1  # article tokens per window after BOS
    if not (0 < stride <= span):
        raise ValueError("need 0 < stride <= window - 1")
    out, prev_end, k = [], 0, 0
    while prev_end < n_tokens:
        start = k * stride
        end = min(start + span, n_tokens)
        out.append((start, end, prev_end))
        prev_end, k = end, k + 1
    return out


def coverage_counts(n_tokens: int, windows) -> list[int]:
    counts = [0] * n_tokens
    for _start, end, score_start in windows:
        for j in range(score_start, end):
            counts[j] += 1
    return counts


@torch.no_grad()
def strided_article_nll(model: LogitsFn, tokens: torch.Tensor, bos_id: int,
                        window: int = 1024, stride: int = 512,
                        windows_fn=strided_windows) -> tuple[float, int]:
    """(sum NLL, scored-token count) for one article under D25."""
    total, count = 0.0, 0
    for start, end, score_start in windows_fn(len(tokens), window, stride):
        ids = torch.cat([tokens.new_tensor([bos_id]), tokens[start:end]]).unsqueeze(0)
        logp = F.log_softmax(model(ids)[0].double(), dim=-1)
        # input position p predicts ids[p + 1]; article token j sits at p + 1 = j - start + 1
        pos = torch.arange(score_start - start, end - start)
        tgt = tokens[score_start:end]
        total += float(-logp[pos, tgt].sum())
        count += end - score_start
    return total, count


def scoring_window_index(j: int, window: int, stride: int) -> int:
    """Closed form: which D25 window scores article token j."""
    span = window - 1
    return 0 if j < span else (j - span) // stride + 1


@torch.no_grad()
def brute_force_article_nll(model: LogitsFn, tokens: torch.Tensor, bos_id: int,
                            window: int = 1024, stride: int = 512) -> tuple[float, int]:
    total = 0.0
    for j in range(len(tokens)):
        start = scoring_window_index(j, window, stride) * stride
        ids = torch.cat([tokens.new_tensor([bos_id]), tokens[start:j]]).unsqueeze(0)
        logp = F.log_softmax(model(ids)[0, -1].double(), dim=-1)
        total += float(-logp[tokens[j]])
    return total, len(tokens)


def corpus_nll(per_article: Sequence[tuple[float, int]]) -> float:
    """Token-weighted: total NLL / total scored tokens (D25)."""
    return sum(s for s, _ in per_article) / sum(n for _, n in per_article)


@torch.no_grad()
def hf_strided_nll(model: LogitsFn, ids: torch.Tensor, max_length: int, stride: int) -> tuple[float, int, list[int]]:
    """Transcription of the HF fixed-length perplexity recipe on a 1-D id tensor.

    Returns (nll_sum as the recipe accumulates it, the recipe's token count,
    the list of label indices that received a loss) so coverage can be compared.
    """
    seq_len = ids.numel()
    nll_sum, n_tokens, prev_end, labelled = 0.0, 0, 0, []
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        inp = ids[begin:end].unsqueeze(0)
        target = inp.clone()
        target[:, :-trg_len] = -100
        logits = model(inp)
        shift_logits, shift_labels = logits[:, :-1].double(), target[:, 1:]
        loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]),
                               shift_labels.reshape(-1), ignore_index=-100)
        num_valid = int((target != -100).sum())
        num_loss_tokens = num_valid - target.size(0)  # the recipe's batch-size correction
        nll_sum += float(loss) * num_loss_tokens
        n_tokens += num_loss_tokens
        labelled += [begin + 1 + i for i, l in enumerate(shift_labels[0].tolist()) if l != -100]
        prev_end = end
        if end == seq_len:
            break
    return nll_sum, n_tokens, labelled


@torch.no_grad()
def lambada_correct_teacher_forced(model: LogitsFn, context: torch.Tensor, target: torch.Tensor) -> bool:
    """D26: correct only if every token of the final word is the greedy prediction."""
    ids = torch.cat([context, target[:-1]]).unsqueeze(0)
    logits = model(ids)[0]
    preds = logits[len(context) - 1:].argmax(dim=-1)
    return bool((preds == target).all())


@torch.no_grad()
def lambada_correct_greedy_decode(model: LogitsFn, context: torch.Tensor, target: torch.Tensor) -> bool:
    ids = context.clone()
    for _ in range(len(target)):
        nxt = model(ids.unsqueeze(0))[0, -1].argmax()
        ids = torch.cat([ids, nxt.view(1)])
    return bool(torch.equal(ids[len(context):], target))

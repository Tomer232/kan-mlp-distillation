"""Checks on the pretrained teacher and tokenizer, shared by scripts/check_teacher.py and tests.

Inputs are short synthetic sentences written for this file. No evaluation or test data is
used (D30), and no published benchmark number is used as a target.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from . import pins, reference_gpt2
from .reference_bpe import ReferenceBPE
from .teacher import blocks, check_teacher_structure, logits, mlp_hooks, mlp_swap_check, validate_hooks

SYNTHETIC_TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "In 2026 the committee met twice, on 3 March and 17 November, and approved 4 of 9 proposals.",
    "She said: \"It's fine, we'll see.\"  Then   she left;\nthe door\tclosed.\r\n",
    "Ünïcödé, naïve café, 東京, emoji 🙂, and a non-breaking\u00a0space.",
    "def f(x):\n    return x ** 2  # square\n",
    "Literal special token in text: <|endoftext|> should never become id 50256 inside a document.",
]

# Cross-implementation anchor for the pinned weights (revision pins.MODEL_REVISION).
# Provenance: computed on 29 Dec 2026 by a separate NumPy float64 implementation, written
# independently of kmd.reference_gpt2, from the raw pinned safetensors tensors. It is not a
# published value. Input: <|endoftext|> + "Hello, world!".
ANCHOR = {
    "ids": [50256, 15496, 11, 995, 0],
    "mean_shifted_nll": 4.545371517646288,
    "argmax": [198, 11, 314, 0, 198],
    "final_logits_at_ids": [-104.15469603206904, -105.36063228531086, -107.52048118410127,
                            -109.66368664168405, -106.38257781684928],
}


def tokenizer_check(snapshot: str | Path, texts=SYNTHETIC_TEXTS) -> dict:
    """The fast tokenizer used by the data pipeline must equal the reference BPE.

    The exception is the literal "<|endoftext|>" string: `tokenizers` parses it as the special
    token, the reference encodes it as text. The data pipeline skips such documents, so the
    check confirms that the special id appears exactly where the literal occurs.
    """
    from .build import hf_tokenizer

    snapshot = Path(snapshot)
    fast = hf_tokenizer(snapshot)
    ref = ReferenceBPE(snapshot / "vocab.json", snapshot / "merges.txt")
    out = {"texts": len(texts), "equal": 0, "contains_literal_eot": 0}
    for text, ids in zip(texts, fast.encode_batch(texts)):
        if "<|endoftext|>" in text:
            out["contains_literal_eot"] += 1
            if pins.EOT_ID not in ids or pins.EOT_ID in ref.encode(text):
                raise AssertionError("literal <|endoftext|> handling differs from expectation")
            continue
        r = ref.encode(text)
        if ids != r:
            raise AssertionError(f"tokenizer mismatch on {text!r}: {ids} vs {r}")
        out["equal"] += 1
    if fast.encode_batch(["Hello, world!"])[0] != ANCHOR["ids"][1:]:
        raise AssertionError("anchor input does not tokenize as expected")
    return out


def reference_check(model: torch.nn.Module, snapshot: str | Path, ids: list[int],
                    logit_rtol: float = 1e-5, act_rtol: float = 1e-4) -> dict:
    """Compare the HF fp32 teacher with the independent float64 reference on one sequence.

    Checks logits, the argmax, the shifted NLL, and the D2 pair (MLP input and output) of every
    layer as captured by our hooks. Tolerances are relative to the largest |value| (at least 1):
    fp32 accumulation over 768-3072 terms gives errors of order 1e-6 of the magnitude.
    """
    state = reference_gpt2.load_state(snapshot)
    ref = reference_gpt2.forward(state, ids, n_head=model.config.n_head, eps=model.config.layer_norm_epsilon)
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    got = {}
    layers = list(range(len(blocks(model))))
    with torch.inference_mode(), mlp_hooks(model, layers, lambda i, a, b: got.update({i: (a[0].double().cpu().numpy(),
                                                                                         b[0].double().cpu().numpy())})):
        hf = model(input_ids=x, use_cache=False).logits[0].double().cpu().numpy()
    report = {"tokens": len(ids), "max_abs_logit_err": float(np.abs(hf - ref["logits"]).max()),
              "argmax_equal": bool((hf.argmax(-1) == ref["logits"].argmax(-1)).all()),
              "nll_hf": reference_gpt2.shifted_nll(hf, ids), "nll_ref": reference_gpt2.shifted_nll(ref["logits"], ids),
              "layers": {}}
    worst = 0.0
    for i in layers:
        errs = {}
        for name, a, b in (("x", got[i][0], ref["mlp_in"][i]), ("y", got[i][1], ref["mlp_out"][i])):
            errs[name] = float(np.abs(a - b).max() / max(1.0, np.abs(b).max()))
        report["layers"][f"{i:02d}"] = errs
        worst = max(worst, *errs.values())
    report["max_rel_activation_err"] = worst
    logit_tol = logit_rtol * max(1.0, float(np.abs(ref["logits"]).max()))
    report["logit_tolerance"] = logit_tol
    if report["max_abs_logit_err"] > logit_tol or not report["argmax_equal"] or worst > act_rtol:
        raise AssertionError(f"HF teacher disagrees with the float64 reference: {report}")
    return report


def anchor_check(model: torch.nn.Module, snapshot: str | Path) -> dict:
    """Reproduce the cross-implementation anchor with both our reference and the HF teacher."""
    ids = ANCHOR["ids"]
    state = reference_gpt2.load_state(snapshot)
    ref = reference_gpt2.forward(state, ids, n_head=model.config.n_head)
    nll_ref = reference_gpt2.shifted_nll(ref["logits"], ids)
    device = next(model.parameters()).device
    hf = logits(model, torch.tensor([ids], device=device))[0].double().cpu().numpy()
    report = {
        "nll_ref_minus_anchor": nll_ref - ANCHOR["mean_shifted_nll"],
        "nll_hf_minus_anchor": reference_gpt2.shifted_nll(hf, ids) - ANCHOR["mean_shifted_nll"],
        "ref_logits_max_abs_err": float(np.abs(ref["logits"][-1, ids] - ANCHOR["final_logits_at_ids"]).max()),
        "hf_logits_max_abs_err": float(np.abs(hf[-1, ids] - ANCHOR["final_logits_at_ids"]).max()),
        "argmax_ref": ref["logits"].argmax(-1).tolist(), "argmax_hf": hf.argmax(-1).tolist(),
    }
    ok = (abs(report["nll_ref_minus_anchor"]) < 1e-9 and report["ref_logits_max_abs_err"] < 1e-8
          and abs(report["nll_hf_minus_anchor"]) < 1e-4 and report["hf_logits_max_abs_err"] < 1e-3
          and report["argmax_ref"] == ANCHOR["argmax"] == report["argmax_hf"])
    if not ok:
        raise AssertionError(f"anchor not reproduced: {report}")
    return report


def determinism_check(model: torch.nn.Module, ids: torch.Tensor) -> dict:
    """D33.11 for the teacher: two forward passes give bitwise identical logits."""
    a = logits(model, ids)
    b = logits(model, ids)
    if not torch.equal(a, b):
        raise AssertionError("teacher forward is not bitwise deterministic")
    return {"bitwise_equal": True}


def run_teacher_checks(model: torch.nn.Module, snapshot: str | Path) -> dict:
    from .build import hf_tokenizer

    tok = hf_tokenizer(snapshot)
    text = " ".join(t for t in SYNTHETIC_TEXTS if "<|endoftext|>" not in t)
    ids = [pins.EOT_ID] + tok.encode_batch([text])[0][:63]
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    return {
        "structure": check_teacher_structure(model),
        "tokenizer": tokenizer_check(snapshot),
        "hook_validation": {f"{i:02d}": v for i, v in validate_hooks(model, x).items()},
        "mlp_swap_D33_1": {f"{i:02d}": v for i, v in mlp_swap_check(model, x).items()},
        "reference_float64": reference_check(model, snapshot, ids),
        "anchor": anchor_check(model, snapshot),
        "determinism": determinism_check(model, x),
    }

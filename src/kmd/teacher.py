"""The frozen GPT-2 teacher (D1, D2): loading, MLP hooks, hook validation and MLP swapping.

D2 fixes the hook point: the student input is the output of the frozen `ln_2` and the target
is the output of `transformer.h[i].mlp` (after `c_proj` and the dropout, which is the
identity in eval mode), before the residual addition. A forward hook on `h[i].mlp` sees
exactly that pair; `validate_hooks` checks it against the block's arithmetic.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Callable, Iterator, Sequence

import torch
from torch import nn

from . import pins


def snapshot_path(cache_dir: str | None = None, offline: bool = False) -> Path:
    """Local snapshot of the pinned model files, downloaded anonymously if needed.

    The cache is passed explicitly (default $HF_HUB_CACHE) because huggingface_hub reads the
    environment only once, at import time.
    """
    import os

    from huggingface_hub import snapshot_download

    cache_dir = cache_dir or os.environ.get("HF_HUB_CACHE")
    path = snapshot_download(pins.MODEL_ID, revision=pins.MODEL_REVISION, token=False,
                             allow_patterns=list(pins.MODEL_FILES), cache_dir=cache_dir,
                             local_files_only=offline)
    return Path(path)


def load_teacher(path: str | Path, device: str | torch.device = "cpu",
                 dtype: torch.dtype = torch.float32) -> nn.Module:
    """GPT2LMHeadModel in eval mode, frozen, eager attention, KV cache off (D1)."""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained(str(path), local_files_only=True, use_safetensors=True,
                                            attn_implementation=pins.ATTN_IMPLEMENTATION, dtype=dtype)
    model.config.use_cache = False
    model.requires_grad_(False).eval().to(device)
    return model


def blocks(model: nn.Module) -> nn.ModuleList:
    return model.transformer.h


def check_teacher_structure(model: nn.Module, expect_gpt2_small: bool = True) -> dict:
    """Frozen, eval-mode, eager attention and (optionally) the GPT-2 small MLP size (D3)."""
    if model.training:
        raise AssertionError("teacher is in training mode")
    if any(p.requires_grad for p in model.parameters()):
        raise AssertionError("teacher has trainable parameters")
    attn = getattr(model.config, "_attn_implementation", None)
    if attn != pins.ATTN_IMPLEMENTATION:
        raise AssertionError(f"attention implementation is {attn}, expected {pins.ATTN_IMPLEMENTATION}")
    counts = [sum(p.numel() for p in b.mlp.parameters()) for b in blocks(model)]
    if expect_gpt2_small:
        if len(counts) != pins.N_LAYER or any(c != pins.MLP_PARAMS for c in counts):
            raise AssertionError(f"unexpected MLP parameter counts {counts}")
    return {"n_layer": len(counts), "mlp_params": counts[0], "attn_implementation": attn}


def _first(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def _hook_input(args, kwargs):
    """First positional input of a module call, or its `hidden_states` keyword."""
    if args:
        return args[0]
    if "hidden_states" in kwargs:
        return kwargs["hidden_states"]
    raise RuntimeError("cannot find the module input in the hook arguments")


class StopForward(Exception):
    """Raised from a hook to skip the rest of the forward pass."""


@contextlib.contextmanager
def mlp_hooks(model: nn.Module, layers: Sequence[int],
              fn: Callable[[int, torch.Tensor, torch.Tensor], None],
              stop_after: int | None = None) -> Iterator[None]:
    """Call fn(layer, mlp_input, mlp_output) during the forward pass.

    If stop_after is given, StopForward is raised after that layer's MLP, so later blocks,
    ln_f and the LM head are not computed. Use `run_until` to swallow it.
    """
    handles = []

    def make(i):
        def hook(module, args, kwargs, output):
            fn(i, _hook_input(args, kwargs), _first(output))
            if stop_after is not None and i == stop_after:
                raise StopForward
        return hook

    try:
        for i in layers:
            handles.append(blocks(model)[i].mlp.register_forward_hook(make(i), with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


def run_until(model: nn.Module, input_ids: torch.Tensor) -> None:
    """Run the transformer trunk (no LM head) and swallow StopForward."""
    try:
        model.transformer(input_ids=input_ids, use_cache=False)
    except StopForward:
        pass


@contextlib.contextmanager
def swap_mlp(model: nn.Module, layer: int, module: nn.Module) -> Iterator[nn.Module]:
    """Temporarily replace transformer.h[layer].mlp (D2). Yields the original module."""
    block = blocks(model)[layer]
    original = block.mlp
    block.mlp = module
    try:
        yield original
    finally:
        block.mlp = original


@torch.inference_mode()
def validate_hooks(model: nn.Module, input_ids: torch.Tensor, layers: Sequence[int] | None = None,
                   rtol: float = 1e-5, atol: float = 1e-5) -> dict:
    """Check that the MLP hook captures exactly the D2 pair, for every requested layer.

    For each block i:
      1. the MLP input equals the output of ln_2 (bitwise: it is the same tensor)
      2. the MLP input equals ln_2 applied to the block input plus the attention output
      3. replaying the MLP on the captured input reproduces the captured output
      4. block output == block input + attention output + MLP output (pre-residual target)
      5. the block input equals hidden_states[i] from output_hidden_states
    Raises AssertionError on failure; returns the maximum absolute error of each check.
    """
    layers = list(range(len(blocks(model)))) if layers is None else list(layers)
    rec: dict[int, dict[str, torch.Tensor]] = {i: {} for i in layers}
    handles = []

    def save(i, key, which):
        def hook(module, args, kwargs, output):
            t = _hook_input(args, kwargs) if which == "in" else _first(output)
            rec[i][key] = t.detach().clone()
        return hook

    for i in layers:
        b = blocks(model)[i]
        for mod, key, which in ((b, "block_in", "in"), (b, "block_out", "out"),
                                (b.ln_2, "ln2_out", "out"), (b.attn, "attn_out", "out"),
                                (b.mlp, "mlp_in", "in"), (b.mlp, "mlp_out", "out")):
            handles.append(mod.register_forward_hook(save(i, key, which), with_kwargs=True))
    try:
        out = model.transformer(input_ids=input_ids, use_cache=False, output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()
    hidden = out.hidden_states
    report = {}

    def err(a, b):
        return float((a.double() - b.double()).abs().max())

    for i in layers:
        r = rec[i]
        b = blocks(model)[i]
        resid = r["block_in"] + r["attn_out"]
        checks = {
            "mlp_in_is_ln2_out": err(r["mlp_in"], r["ln2_out"]),
            "mlp_in_vs_ln2_recomputed": err(r["mlp_in"], b.ln_2(resid)),
            "mlp_replay": err(b.mlp(r["mlp_in"]), r["mlp_out"]),
            "block_residual": err(r["block_out"], resid + r["mlp_out"]),
            "block_in_vs_hidden_states": err(r["block_in"], hidden[i]),
        }
        if checks["mlp_in_is_ln2_out"] != 0.0:
            raise AssertionError(f"layer {i}: MLP input is not the ln_2 output")
        scale = max(1.0, float(r["block_out"].abs().max()))
        for key, value in checks.items():
            tol = atol + rtol * scale
            if value > tol:
                raise AssertionError(f"layer {i}: {key} error {value:.3g} > {tol:.3g}")
        report[i] = checks
    return report


def logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(input_ids=input_ids, use_cache=False).logits


def kl_teacher_student(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """Mean forward KL(p || q) per position in fp64, for the D33.1 swap check only."""
    lp = torch.log_softmax(p_logits.double(), -1)
    lq = torch.log_softmax(q_logits.double(), -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def mlp_swap_check(model: nn.Module, input_ids: torch.Tensor, layers: Sequence[int] | None = None) -> dict:
    """D33.1: swapping in a copy of the original MLP gives identical logits and zero MSE.

    For each layer, a deep copy of the original MLP is swapped in. The check requires
    KL(p_teacher || p_swapped) < 1e-6, identical logits, and zero MSE between the copy's output
    and the original MLP output on the same captured inputs.
    """
    import copy

    layers = list(range(len(blocks(model)))) if layers is None else list(layers)
    base = logits(model, input_ids)
    report = {}
    for i in layers:
        captured = {}
        with mlp_hooks(model, [i], lambda l, x, y: captured.update(x=x.clone(), y=y.clone())):
            logits(model, input_ids)
        clone = copy.deepcopy(blocks(model)[i].mlp)
        with swap_mlp(model, i, clone) as original:
            swapped = logits(model, input_ids)
            with torch.inference_mode():
                mse = float(((clone(captured["x"]) - original(captured["x"])) ** 2).mean())
        kl = kl_teacher_student(base, swapped)
        max_diff = float((base - swapped).abs().max())
        if not (kl < 1e-6 and max_diff == 0.0 and mse == 0.0):
            raise AssertionError(f"layer {i}: swap check failed (KL {kl:.3g}, max |dlogit| {max_diff}, MSE {mse})")
        if blocks(model)[i].mlp is not original:
            raise AssertionError("original MLP not restored")
        report[i] = {"kl": kl, "max_abs_logit_diff": max_diff, "mse": mse}
    return report

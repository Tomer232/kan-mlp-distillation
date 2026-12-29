"""Stage-1 activation pairs and position-0 diagnostics (D5, D6).

For each split (S1-train, S1-val) a fixed random subset of windows is drawn from the pool's
packed tokens, and in each window a fixed random subset of 64 positions >= 1 (D5). The same
windows and positions are used for every layer. The teacher runs in fp32 with deterministic
kernels; the MLP input (ln_2 output) and MLP output (pre-residual) at the selected positions
are stored as fp16 memmaps, with the (window, position) index of every pair.

While the windows are processed, every position (not only the sampled ones) feeds the D6
week-1 diagnostic: position 0's share of the MLP output energy per block, and whether the
position-0 input and output are the same vector in every window.

Output layout:

    <out>/pairs-<extract_id>/
        extract.json                 config, provenance, environment, hook validation, stats
        pos0.json                    D6 energy shares and constancy, per split and layer
        pos0_x.npy, pos0_y.npy       fp32 [n_layers, d]: position-0 MLP input and output
        <split>/index.npy            int32 [n_pairs, 2]: window index in the pool, position
        <split>/layerNN.x.npy        fp16 [n_pairs, d]: MLP input (ln_2 output)
        <split>/layerNN.y.npy        fp16 [n_pairs, d]: MLP output before the residual add

Selection rule (provisional, see docs/data-addendum.md): windows are drawn without
replacement and sorted; positions are the first k entries of a random permutation of
1..T-1, sorted. Each draw uses its own NumPy generator seeded by
stable_seed("extract", seed, pool, "windows" | "positions").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from . import FORMAT_VERSION, pins
from .build import load_tokens
from .pools import EXTRACTION_POOLS
from .teacher import blocks, mlp_hooks, run_until, validate_hooks
from .util import atomic_directory, config_id, read_json, sha256_file, stable_seed, write_json

SELECTION_RULE = "windows: choice w/o replacement, sorted; positions: permutation[:k] of 1..T-1, sorted/v1"


def select_windows(n_available: int, n: int, seed: int, pool: str) -> np.ndarray:
    if n > n_available:
        raise ValueError(f"{pool}: need {n} windows, only {n_available} available")
    rng = np.random.default_rng(stable_seed("extract", seed, pool, "windows"))
    return np.sort(rng.choice(n_available, size=n, replace=False)).astype(np.int64)


def select_positions(n_windows: int, k: int, window: int, seed: int, pool: str, dense: bool = False) -> np.ndarray:
    """[n_windows, k] positions in 1..window-1, sorted within each window. Never position 0."""
    if dense:
        return np.tile(np.arange(1, window, dtype=np.int64), (n_windows, 1))
    if not 1 <= k <= window - 1:
        raise ValueError("positions per window must be in 1..window-1")
    rng = np.random.default_rng(stable_seed("extract", seed, pool, "positions"))
    perm = np.argsort(rng.random((n_windows, window - 1)), axis=1, kind="stable")[:, :k]
    return np.sort(perm + 1, axis=1).astype(np.int64)


@dataclass
class ExtractConfig:
    layers: Sequence[int]
    n_windows: Mapping[str, int]                 # pool -> number of windows
    positions_per_window: int = pins.POSITIONS_PER_WINDOW
    dense: bool = False
    seed: int = 0
    batch_size: int = 8
    device: str = "cpu"
    model: dict = field(default_factory=lambda: {"id": pins.MODEL_ID, "revision": pins.MODEL_REVISION})

    def validate(self, n_layer: int) -> None:
        if not self.layers or sorted(set(self.layers)) != list(self.layers):
            raise ValueError("layers must be sorted and unique")
        if self.layers[0] < 0 or self.layers[-1] >= n_layer:
            raise ValueError("layer out of range")
        for pool in self.n_windows:
            if pool not in EXTRACTION_POOLS:
                raise ValueError(f"pool {pool} may not feed activation pairs (D5, D30)")

    def id_payload(self, build_meta: dict) -> dict:
        return {
            "format": FORMAT_VERSION, "kind": "activation-pairs", "model": dict(self.model),
            "build_id": build_meta["build_id"],
            "tokens_sha256": {p: build_meta["pools"][p]["files"]["tokens.npy"] for p in sorted(self.n_windows)},
            "layers": list(self.layers), "n_windows": dict(sorted(self.n_windows.items())),
            "positions_per_window": None if self.dense else self.positions_per_window,
            "dense": self.dense, "seed": self.seed, "selection": SELECTION_RULE,
            "teacher_dtype": "float32", "store_dtype": "float16", "batch_size": self.batch_size,
            "device_type": torch.device(self.device).type,
        }


class _Accum:
    """Per-layer accumulators for the D6 diagnostics, in float64."""

    def __init__(self, d: int, device):
        z = lambda: torch.zeros((), dtype=torch.float64, device=device)
        self.e0, self.e_rest, self.n_windows = z(), z(), 0
        self.sum_y0 = torch.zeros(d, dtype=torch.float64, device=device)
        self.sum_y_rest = torch.zeros(d, dtype=torch.float64, device=device)
        self.x0_ref = self.y0_ref = None
        self.x0_dev = self.y0_dev = 0.0

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        yd = y.double()
        sq = (yd * yd).sum(-1)               # [B, T]
        self.e0 += sq[:, 0].sum()
        self.e_rest += sq[:, 1:].sum()
        self.sum_y0 += yd[:, 0].sum(0)
        self.sum_y_rest += yd[:, 1:].sum((0, 1))
        if self.x0_ref is None:
            self.x0_ref, self.y0_ref = x[0, 0].clone(), y[0, 0].clone()
        self.x0_dev = max(self.x0_dev, float((x[:, 0] - self.x0_ref).abs().max()))
        self.y0_dev = max(self.y0_dev, float((y[:, 0] - self.y0_ref).abs().max()))
        self.n_windows += y.shape[0]

    def report(self, T: int) -> dict:
        n = self.n_windows
        n_rest = n * (T - 1)
        e0, e_rest = float(self.e0), float(self.e_rest)
        ybar = self.sum_y_rest / n_rest                     # mean output over positions >= 1
        # centred energy around ybar: sum ||y - ybar||^2 = sum ||y||^2 - 2 ybar.sum_y + N ||ybar||^2
        c0 = e0 - 2 * float(ybar @ self.sum_y0) + n * float(ybar @ ybar)
        c_rest = e_rest - n_rest * float(ybar @ ybar)
        return {
            "windows": n,
            "energy_share_pos0": e0 / (e0 + e_rest),
            "pos0_to_mean_position_ratio": (e0 / n) / (e_rest / n_rest),
            "centred_energy_share_pos0": c0 / (c0 + c_rest),
            "pos0_input_max_dev_across_windows": self.x0_dev,
            "pos0_output_max_dev_across_windows": self.y0_dev,
            "pos0_output_norm": float(self.y0_ref.double().norm()),
            "mean_output_norm_pos_ge1": (e_rest / n_rest) ** 0.5,
        }


def extract_pairs(cfg: ExtractConfig, model: torch.nn.Module, build_dir: str | Path, out_root: str | Path,
                  extra_meta: dict | None = None, log=print) -> Path:
    build_dir = Path(build_dir)
    build_meta = read_json(build_dir / "build.json")
    n_layer = len(blocks(model))
    cfg.validate(n_layer)
    payload = cfg.id_payload(build_meta)
    extract_id = config_id(payload)
    final = Path(out_root) / f"pairs-{extract_id}"
    if final.exists():
        raise FileExistsError(f"extraction already exists: {final}")
    device = torch.device(cfg.device)
    d = model.config.n_embd
    layers = list(cfg.layers)
    t0 = time.time()
    with atomic_directory(final) as tmp:
        hook_report = None
        stats: dict = {}
        pos0: dict = {}
        pos0_vectors = None
        for pool, n_win in cfg.n_windows.items():
            tokens = load_tokens(build_dir, pool)
            if sha256_file(build_dir / pool / "tokens.npy") != build_meta["pools"][pool]["files"]["tokens.npy"]:
                raise RuntimeError(f"{pool}: token file does not match its manifest")
            T = tokens.shape[1]
            win = select_windows(tokens.shape[0], n_win, cfg.seed, pool)
            pos = select_positions(n_win, cfg.positions_per_window, T, cfg.seed, pool, cfg.dense)
            k = pos.shape[1]
            n_pairs = n_win * k
            (tmp / pool).mkdir()
            index = np.empty((n_pairs, 2), dtype=np.int32)
            index[:, 0] = np.repeat(win, k)
            index[:, 1] = pos.reshape(-1)
            np.save(tmp / pool / "index.npy", index)
            mm = {}
            for i in layers:
                for kind in ("x", "y"):
                    mm[i, kind] = np.lib.format.open_memmap(tmp / pool / f"layer{i:02d}.{kind}.npy",
                                                            mode="w+", dtype=np.float16, shape=(n_pairs, d))
            acc = {i: _Accum(d, device) for i in layers}
            q = {(i, kind): [0.0, 0.0, 0.0] for i in layers for kind in ("x", "y")}  # sq err, sq, max abs

            if hook_report is None:
                first = torch.from_numpy(tokens[win[:1]].astype(np.int64)).to(device)
                hook_report = validate_hooks(model, first, layers)
                log(f"hook validation passed on {len(layers)} layers")

            for b0 in range(0, n_win, cfg.batch_size):
                b1 = min(b0 + cfg.batch_size, n_win)
                ids = torch.from_numpy(tokens[win[b0:b1]].astype(np.int64)).to(device)
                if not bool((ids[:, 0] == pins.EOT_ID).all()):
                    raise RuntimeError("window without <|endoftext|> at position 0 (D6)")
                gather = torch.from_numpy(pos[b0:b1]).to(device)[..., None].expand(-1, -1, d)
                got = {}

                def on_mlp(i, x, y):
                    acc[i].update(x, y)
                    got[i] = (x.gather(1, gather).float().cpu().numpy(), y.gather(1, gather).float().cpu().numpy())

                with torch.inference_mode(), mlp_hooks(model, layers, on_mlp, stop_after=layers[-1]):
                    run_until(model, ids)
                rows = slice(b0 * k, b1 * k)
                for i in layers:
                    for kind, arr32 in zip(("x", "y"), got[i]):
                        arr32 = arr32.reshape(-1, d)
                        arr16 = arr32.astype(np.float16)
                        if not np.isfinite(arr16).all():
                            raise FloatingPointError(f"layer {i} {kind}: value outside the fp16 range")
                        diff = arr16.astype(np.float64) - arr32
                        q[i, kind][0] += float((diff * diff).sum())
                        q[i, kind][1] += float((arr32.astype(np.float64) ** 2).sum())
                        q[i, kind][2] = max(q[i, kind][2], float(np.abs(arr32).max()))
                        mm[i, kind][rows] = arr16
                if b0 // cfg.batch_size % 50 == 0:
                    log(f"{pool}: {b1}/{n_win} windows")
            for key in list(mm):
                mm.pop(key).flush()  # drop every reference so the file handles close (Windows)
            pos0[pool] = {i: acc[i].report(T) for i in layers}
            stats[pool] = {
                "n_windows": n_win, "positions_per_window": k, "n_pairs": n_pairs,
                "fp16": {f"layer{i:02d}.{kind}": {"relative_sq_error": q[i, kind][0] / q[i, kind][1],
                                                   "max_abs": q[i, kind][2]}
                         for i in layers for kind in ("x", "y")},
            }
            if pos0_vectors is None:
                pos0_vectors = (torch.stack([acc[i].x0_ref for i in layers]).float().cpu().numpy(),
                                torch.stack([acc[i].y0_ref for i in layers]).float().cpu().numpy())
            log(f"{pool}: {n_pairs} pairs x {len(layers)} layers written")
        np.save(tmp / "pos0_x.npy", pos0_vectors[0])
        np.save(tmp / "pos0_y.npy", pos0_vectors[1])
        write_json(tmp / "pos0.json", {"layers": layers, "definition": POS0_DEFINITION,
                                       "splits": {p: {f"{i:02d}": r for i, r in v.items()} for p, v in pos0.items()}})
        files = {p.relative_to(tmp).as_posix(): sha256_file(p) for p in sorted(tmp.rglob("*")) if p.is_file()}
        meta = {"extract_id": extract_id, "config": payload, "build_dir_name": build_dir.name,
                "hook_validation": {f"{i:02d}": v for i, v in hook_report.items()}, "stats": stats,
                "seconds": round(time.time() - t0, 1), "files": files, **(extra_meta or {})}
        write_json(tmp / "extract.json", meta)
    log(f"extraction {extract_id} done in {meta['seconds']} s")
    return final


POS0_DEFINITION = (
    "Over every position of the processed windows. energy_share_pos0 = sum_w ||y_w0||^2 / sum_w sum_t ||y_wt||^2; "
    "pos0_to_mean_position_ratio = mean ||y_w0||^2 / mean over t>=1 of ||y_wt||^2; centred_energy_share_pos0 uses "
    "||y - ybar||^2 with ybar the mean output over positions >= 1 (the FVU denominator of D12). y is the MLP output "
    "before the residual addition (D2), computed in fp32."
)


def load_pairs(extract_dir: str | Path, split: str, layer: int):
    """(x, y, index) as read-only memmaps."""
    root = Path(extract_dir) / split
    return (np.load(root / f"layer{layer:02d}.x.npy", mmap_mode="r"),
            np.load(root / f"layer{layer:02d}.y.npy", mmap_mode="r"),
            np.load(root / "index.npy", mmap_mode="r"))


def verify_extraction(extract_dir: str | Path, build_dir: str | Path, model: torch.nn.Module | None = None,
                      n_check_batches: int = 1, device: str = "cpu") -> dict:
    """Integrity checks, index checks and (with a model) a replay of stored pairs.

    - every file hash matches extract.json (D32)
    - index: positions in 1..T-1 (never 0, D6), windows sorted and in range, k distinct sorted
      positions per window
    - the build's token files still match the hashes the extraction used
    - with a model: the first `n_check_batches` extraction batches of each split are replayed
      with the extraction's own batch shape and code path. On the extraction's device type the
      stored fp16 values must be reproduced bitwise (D33.11; a D33.2 precursor: stored offline
      pairs equal the in-model activations). On another device type, where kernels differ, the
      error must stay within one fp16 ulp of the fresh fp32 value.
    """
    extract_dir, build_dir = Path(extract_dir), Path(build_dir)
    meta = read_json(extract_dir / "extract.json")
    for rel, digest in meta["files"].items():
        if sha256_file(extract_dir / rel) != digest:
            raise AssertionError(f"{rel}: hash mismatch")
    build_meta = read_json(build_dir / "build.json")
    if build_meta["build_id"] != meta["config"]["build_id"]:
        raise AssertionError("extraction belongs to a different build")
    report = {}
    layers = meta["config"]["layers"]
    batch = meta["config"]["batch_size"]
    same_device = model is not None and torch.device(device).type == meta["config"]["device_type"]
    for split, n_win in meta["config"]["n_windows"].items():
        if sha256_file(build_dir / split / "tokens.npy") != meta["config"]["tokens_sha256"][split]:
            raise AssertionError(f"{split}: token file changed since extraction")
        tokens = load_tokens(build_dir, split)
        T = tokens.shape[1]
        index = np.load(extract_dir / split / "index.npy")
        k = meta["stats"][split]["positions_per_window"]
        if index.shape != (n_win * k, 2):
            raise AssertionError(f"{split}: index shape {index.shape}")
        w, p = index[:, 0].reshape(n_win, k), index[:, 1].reshape(n_win, k)
        if (p < 1).any() or (p >= T).any():
            raise AssertionError(f"{split}: position outside 1..T-1")
        if not (w == w[:, :1]).all() or (np.diff(w[:, 0]) <= 0).any() or w.max() >= tokens.shape[0]:
            raise AssertionError(f"{split}: bad window index")
        if (np.diff(p, axis=1) <= 0).any():
            raise AssertionError(f"{split}: positions not distinct and sorted")
        result = {"pairs": int(index.shape[0])}
        if model is not None:
            worst, exact, total, n_windows = 0.0, 0, 0, 0
            stored = {(i, kind): arr for i in layers
                      for kind, arr in zip(("x", "y"), load_pairs(extract_dir, split, i)[:2])}
            for b0 in range(0, min(n_check_batches * batch, n_win), batch):
                b1 = min(b0 + batch, n_win)
                ids = torch.from_numpy(tokens[w[b0:b1, 0]].astype(np.int64)).to(device)
                gather = torch.from_numpy(p[b0:b1]).to(device)[..., None].expand(-1, -1, model.config.n_embd)
                got = {}

                def on_mlp(i, x, y):
                    got[i] = (x.gather(1, gather).float().cpu().numpy(), y.gather(1, gather).float().cpu().numpy())

                with torch.inference_mode(), mlp_hooks(model, layers, on_mlp, stop_after=layers[-1]):
                    run_until(model, ids)
                n_windows += b1 - b0
                for i in layers:
                    for kind, fresh32 in zip(("x", "y"), got[i]):
                        fresh32 = fresh32.reshape(-1, fresh32.shape[-1])
                        old = np.asarray(stored[i, kind][b0 * k:b1 * k], dtype=np.float32)
                        exact += int((fresh32.astype(np.float16).astype(np.float32) == old).sum())
                        total += old.size
                        ulp = np.spacing(np.abs(fresh32).astype(np.float16)).astype(np.float32)
                        worst = max(worst, float((np.abs(old - fresh32) / ulp).max()))
            del stored
            result.update({"replayed_windows": n_windows, "batch_size": batch, "same_device_type": same_device,
                           "max_error_in_fp16_ulps": worst, "bitwise_equal_fraction": exact / total})
            if same_device and exact != total:
                raise AssertionError(f"{split}: replay on the extraction device is not bitwise identical "
                                     f"({exact}/{total} values equal, worst {worst:.2f} ulps)")
            if worst > 1.0:
                raise AssertionError(f"{split}: stored pairs differ from the replay by {worst:.2f} fp16 ulps")
        report[split] = result
    return report

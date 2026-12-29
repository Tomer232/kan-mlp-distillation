"""D33 items 10 and 11: seeds, determinism, checkpoint resume, A1/A2 prefix.

* :func:`derive_seed` / :func:`named_generators` -- D27's independent named
  RNG streams (init, data order, diagnostics) derived with SHA-256, so the
  values do not depend on ``PYTHONHASHSEED`` or process (Python's ``hash()``
  would).
* :func:`set_deterministic` -- the switches a bitwise-deterministic GPU run
  needs. On this CPU-only laptop only the CPU side is exercised.
* :class:`ReferenceRun` -- a *toy* training loop with the same moving parts as
  a stage-2 run: a student initialised from the ``init`` stream, a synthetic
  "text" stream indexed by update, a ``diagnostics`` stream drawn every few
  updates (D16), a stochastic op on the global RNG, AdamW (wd 0), 100-step-
  style warm-up then constant LR or cosine decay (D17), and clipping at 1.0.
  Its checkpoint holds model, optimiser, scheduler, step and every RNG state
  (D32). Flags switch individual pieces off so tests can show the checks fail
  when something is missing. **It is not the stage-2 trainer.**
* :func:`check_resume_equivalence`, :func:`check_a1_a2_prefix`,
  :func:`check_bitwise_determinism`, :func:`state_digest`.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import random
from dataclasses import dataclass, field

import torch
from torch import nn

STREAMS = ("init", "data_order", "diagnostics")


def derive_seed(master_seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"kan-mlp-distillation:{master_seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def named_generators(master_seed: int, names=STREAMS, device: str = "cpu") -> dict[str, torch.Generator]:
    return {n: torch.Generator(device=device).manual_seed(derive_seed(master_seed, n)) for n in names}


def set_deterministic(seed: int) -> dict:
    """Seed global RNGs and turn on deterministic kernels. Returns the settings
    to record in the run config (D32). ``CUBLAS_WORKSPACE_CONFIG`` must be set
    before CUDA initialises, so call this first in the process."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "seed": seed,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "torch": torch.__version__,
    }


def state_digest(tensors: dict[str, torch.Tensor]) -> str:
    """SHA-256 over names, dtypes, shapes and raw bytes, in sorted name order."""
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(bytes(t.reshape(-1).view(torch.uint8).tolist()))
    return h.hexdigest()


# --------------------------------------------------------------------------
# Toy run
# --------------------------------------------------------------------------

@dataclass
class RunConfig:
    seed: int = 0
    d: int = 6
    hidden: int = 10
    batch: int = 8
    lr: float = 3e-3
    warmup: int = 3
    schedule: str = "constant"   # or "cosine"
    horizon: int = 20            # cosine decays to zero here
    diag_every: int = 4
    clip: float = 1.0
    dropout: float = 0.1         # uses the global RNG on purpose
    dtype: torch.dtype = torch.float64
    # Fault switches for negative tests.
    ckpt_optimizer: bool = True
    ckpt_scheduler: bool = True
    ckpt_rng: bool = True
    shared_stream: bool = False  # one generator for data and diagnostics


class _Student(nn.Module):
    def __init__(self, d, hidden, p):
        super().__init__()
        self.fc = nn.Linear(d, hidden)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(hidden, d)

    def forward(self, x):
        return self.out(self.drop(torch.tanh(self.fc(x))))


def lr_factor(step: int, cfg: RunConfig) -> float:
    if step < cfg.warmup:
        return (step + 1) / cfg.warmup
    if cfg.schedule == "constant":
        return 1.0
    if cfg.schedule == "cosine":
        progress = min(1.0, (step - cfg.warmup) / max(1, cfg.horizon - cfg.warmup))
        return 0.5 * (1 + math.cos(math.pi * progress))
    raise ValueError(cfg.schedule)


def lr_trajectory(cfg: RunConfig, n: int) -> list[float]:
    return [cfg.lr * lr_factor(s, cfg) for s in range(n)]


class ReferenceRun:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        gens = named_generators(cfg.seed)
        if cfg.shared_stream:
            gens["diagnostics"] = gens["data_order"]
        self.gens = gens
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive_seed(cfg.seed, "init"))
            self.model = _Student(cfg.d, cfg.hidden, cfg.dropout).to(cfg.dtype)
        # Fixed synthetic "teacher" for targets; part of the task, not trained.
        tg = torch.Generator().manual_seed(1234)
        self.w_teacher = torch.randn(cfg.d, cfg.d, generator=tg, dtype=cfg.dtype)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=0.0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: lr_factor(s, cfg))
        self.step_idx = 0
        self.losses: list[float] = []
        self.diag: list[float] = []

    def _batch(self):
        x = torch.randn(self.cfg.batch, self.cfg.d, generator=self.gens["data_order"], dtype=self.cfg.dtype)
        return x, torch.sin(x @ self.w_teacher)

    def step(self) -> None:
        self.model.train()
        x, y = self._batch()
        loss = (self.model(x) - y).pow(2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip)
        self.opt.step()
        self.sched.step()
        self.losses.append(float(loss.detach()))
        self.step_idx += 1
        if self.step_idx % self.cfg.diag_every == 0:
            # D16 diagnostics: outside training, own stream, must not shift data order.
            idx = torch.randint(0, 1000, (4,), generator=self.gens["diagnostics"])
            self.diag.append(float(idx.sum()))

    def run(self, n: int, snapshot_at: int | None = None):
        snap = None
        for _ in range(n):
            self.step()
            if snapshot_at is not None and self.step_idx == snapshot_at:
                snap = self.params()
        return snap

    def params(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def full_state(self) -> dict[str, torch.Tensor]:
        """Params plus flattened optimiser state, for bitwise comparison."""
        out = {f"model.{k}": v for k, v in self.params().items()}
        for pid, st in self.opt.state_dict()["state"].items():
            for k, v in st.items():
                if torch.is_tensor(v):
                    out[f"opt.{pid}.{k}"] = v.detach().clone()
        return out

    # -- checkpointing (D32: model, optimiser, scheduler, RNG) --------------
    def save(self, path_or_buffer) -> None:
        ckpt = {"step": self.step_idx, "model": self.model.state_dict(),
                "losses": list(self.losses), "diag": list(self.diag)}
        if self.cfg.ckpt_optimizer:
            ckpt["optimizer"] = self.opt.state_dict()
        if self.cfg.ckpt_scheduler:
            ckpt["scheduler"] = self.sched.state_dict()
        if self.cfg.ckpt_rng:
            ckpt["rng"] = {
                "torch_cpu": torch.get_rng_state(),
                "python": random.getstate(),
                "named": {n: g.get_state() for n, g in self.gens.items()},
            }
            if torch.cuda.is_available():
                ckpt["rng"]["torch_cuda"] = torch.cuda.get_rng_state_all()
        torch.save(ckpt, path_or_buffer)

    @classmethod
    def resume(cls, cfg: RunConfig, path_or_buffer) -> "ReferenceRun":
        run = cls(cfg)
        if isinstance(path_or_buffer, io.BytesIO):
            path_or_buffer.seek(0)
        # Our own checkpoint written by save(); contains a Python RNG tuple.
        ckpt = torch.load(path_or_buffer, weights_only=False)
        run.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            run.opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            run.sched.load_state_dict(ckpt["scheduler"])
        if "rng" in ckpt:
            torch.set_rng_state(ckpt["rng"]["torch_cpu"])
            random.setstate(ckpt["rng"]["python"])
            for n, st in ckpt["rng"]["named"].items():
                run.gens[n].set_state(st)
            if "torch_cuda" in ckpt["rng"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(ckpt["rng"]["torch_cuda"])
        run.step_idx = ckpt["step"]
        run.losses = list(ckpt["losses"])
        run.diag = list(ckpt["diag"])
        return run


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def _assert_bitwise(a: dict, b: dict, what: str) -> None:
    assert a.keys() == b.keys(), f"{what}: different tensor sets"
    diff = sorted(k for k in a if not torch.equal(a[k], b[k]))
    assert not diff, f"{what}: tensors differ: {diff}"


def check_resume_equivalence(cfg: RunConfig, n_total: int, n_split: int, path) -> dict:
    """Item 10: run n_split, checkpoint to ``path``, resume in a fresh object
    (global RNG deliberately disturbed), finish; compare bitwise to an
    uninterrupted run. The checkpoint goes through a real file."""
    torch.manual_seed(999)
    random.seed(999)
    straight = ReferenceRun(cfg)
    straight.run(n_total)

    torch.manual_seed(999)
    random.seed(999)
    first = ReferenceRun(cfg)
    first.run(n_split)
    first.save(path)
    del first
    torch.manual_seed(12345)  # a crash and restart would not preserve the global RNG
    random.seed(12345)
    resumed = ReferenceRun.resume(cfg, path)
    resumed.run(n_total - n_split)

    _assert_bitwise(straight.full_state(), resumed.full_state(), "resume")
    assert straight.losses == resumed.losses, "resume: loss history differs"
    assert straight.diag == resumed.diag, "resume: diagnostics stream differs"
    return {"digest": state_digest(straight.full_state())}


def check_a1_a2_prefix(cfg_a1: RunConfig, cfg_a2: RunConfig, n: int, m: int) -> str:
    """Item 10, second part: A2 continues A1 on fresh text. When the LR
    trajectories agree through N, A2's state at N must equal A1's final state
    bitwise. Returns "equal" or "not_applicable" (trajectories differ)."""
    if m <= n:
        raise ValueError("A2 must run longer than A1")
    if lr_trajectory(cfg_a1, n) != lr_trajectory(cfg_a2, n):
        return "not_applicable"
    torch.manual_seed(7)
    a1 = ReferenceRun(cfg_a1)
    a1.run(n)
    torch.manual_seed(7)
    a2 = ReferenceRun(cfg_a2)
    snap = a2.run(m, snapshot_at=n)
    _assert_bitwise(a1.params(), snap, "A1 vs A2 prefix")
    assert a1.losses == a2.losses[:n], "A1 vs A2 prefix: loss history differs"
    return "equal"


def check_bitwise_determinism(cfg: RunConfig, n: int) -> str:
    """Item 11 within one process: two fresh runs, same seed, identical state."""
    digests = []
    for _ in range(2):
        torch.manual_seed(5)  # same global seed, as set_deterministic would do
        r = ReferenceRun(cfg)
        r.run(n)
        digests.append((state_digest(r.full_state()), tuple(r.losses)))
    assert digests[0] == digests[1], "same seed gave different results"
    return digests[0][0]


def run_digest_main(seed: int, n: int) -> str:
    """Entry point for the cross-process determinism test."""
    set_deterministic(seed)
    r = ReferenceRun(RunConfig(seed=seed))
    r.run(n)
    return state_digest(r.full_state())


if __name__ == "__main__":  # python -m kan_checks.repro SEED N
    import sys
    print(run_digest_main(int(sys.argv[1]), int(sys.argv[2])))

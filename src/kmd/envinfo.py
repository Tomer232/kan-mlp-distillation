"""Environment fingerprint, determinism settings and code revision (D1, D32, D33.11)."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# On the VM the code runs from a read-only bridge snapshot ~/kan-mlp-distillation/source/<commit>;
# outputs then go to the workspace ~/kan-mlp-distillation. Elsewhere the workspace is the repo.
WORKSPACE = REPO_ROOT.parents[1] if REPO_ROOT.parent.name == "source" else REPO_ROOT
DATA_DIR = WORKSPACE / "data"
PACKAGES = ("torch", "numpy", "transformers", "tokenizers", "huggingface_hub", "safetensors",
            "pyarrow", "fsspec", "regex", "triton", "datasets")


def configure_determinism() -> None:
    """Deterministic kernels, no TF32. Call before any CUDA work.

    CUBLAS_WORKSPACE_CONFIG must be set before the first cuBLAS call for deterministic GEMMs
    on CUDA; it is harmless on CPU.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def configure_hf_env(cache: str | os.PathLike | None = None) -> str:
    """Anonymous, telemetry-free Hub access; cache in `cache`, $HF_HUB_CACHE or <workspace>/data/hf-hub.

    Call before importing huggingface_hub, which reads these variables at import time.
    """
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")
    if cache is not None:
        os.environ["HF_HUB_CACHE"] = str(Path(cache).expanduser().resolve())
    os.environ.setdefault("HF_HUB_CACHE", str(DATA_DIR / "hf-hub"))
    return os.environ["HF_HUB_CACHE"]


def code_revision() -> dict:
    """Commit of the code, from a bridge snapshot directory name or git, plus a content hash.

    The content hash covers every .py file under src/, scripts/ and tests/, so it identifies
    the code even where git is absent (the VM has no git).
    """
    h = hashlib.sha256()
    for sub in ("src", "scripts", "tests"):
        for p in sorted((REPO_ROOT / sub).rglob("*.py")):
            h.update(p.relative_to(REPO_ROOT).as_posix().encode())
            h.update(b"\0")
            h.update(p.read_bytes())
    commit = None
    if re.fullmatch(r"[0-9a-f]{40,64}", REPO_ROOT.name) and REPO_ROOT.parent.name == "source":
        commit = REPO_ROOT.name
    else:
        try:
            out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                 capture_output=True, text=True, timeout=10)
            if out.returncode == 0:
                commit = out.stdout.strip()
                dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                       capture_output=True, text=True, timeout=10).stdout.strip()
                if dirty:
                    commit += "+dirty"
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"commit": commit, "code_sha256": h.hexdigest()}


def environment() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {},
    }
    for name in PACKAGES:
        try:
            info["packages"][name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name()
            info["cudnn"] = torch.backends.cudnn.version()
            info["bf16_native"] = torch.cuda.is_bf16_supported(including_emulation=False)
        info["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        info["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
        info["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    except ImportError:
        pass
    return info


def parse_requirements(path: str | os.PathLike = REPO_ROOT / "requirements.txt",
                       marker_env: dict | None = None) -> dict[str, str]:
    """Pinned versions from requirements.txt that apply to this platform (or to marker_env)."""
    from packaging.requirements import Requirement

    pins = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate(marker_env):
            continue
        key = req.name.lower().replace("_", "-")
        if req.url:
            m = re.search(r"/[A-Za-z0-9_]+-([^-/]+)-cp", req.url)
            pins[key] = m.group(1).replace("%2B", "+") if m else req.url
        else:
            spec = str(req.specifier)
            pins[key] = spec[2:] if spec.startswith("==") else spec
    return pins


def compare_installed(pins: dict[str, str]) -> dict[str, tuple[str, str | None]]:
    """Packages whose installed version differs from the lock: name -> (pinned, installed)."""
    installed = {d.metadata["Name"].lower().replace("_", "-"): d.version
                 for d in md.distributions() if d.metadata["Name"]}
    return {k: (v, installed.get(k)) for k, v in pins.items() if installed.get(k) != v}

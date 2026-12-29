"""The independent BPE reference against `tokenizers` on a toy vocabulary, and the env lock."""
import json

import pytest

from kmd import envinfo
from kmd.reference_bpe import ReferenceBPE, bytes_to_unicode

TEXTS = ["the hello hell", "  the\tthe\n\nthe ", "it's they're 1234 ab12 !!?", "naïve 東京 🙂", "", "x" * 50]


@pytest.fixture
def toy_files(tmp_path):
    base = list(bytes_to_unicode().values())
    merges = [("h", "e"), ("Ġ", "t"), ("Ġt", "he"), ("l", "l"), ("he", "ll"), ("e", "ll"), ("Ġ", "h"), ("Ġh", "ell"),
              ("1", "2"), ("12", "3"), ("'", "s"), ("x", "x"), ("xx", "xx")]
    vocab = {tok: i for i, tok in enumerate(base)}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tmp_path / "merges.txt").write_text("#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in merges) + "\n",
                                         encoding="utf-8")
    return tmp_path, vocab, merges


def test_reference_bpe_matches_tokenizers_on_toy_vocab(toy_files):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    path, vocab, merges = toy_files
    fast = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    fast.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    fast.decoder = decoders.ByteLevel()
    ref = ReferenceBPE(path / "vocab.json", path / "merges.txt")
    for text in TEXTS:
        assert ref.encode(text) == fast.encode(text, add_special_tokens=False).ids, text
    # merges are applied, in rank order: (h,e) wins over (Ġ,h), so " hell" is [Ġ, hell]
    assert ref.encode(" hell") == [vocab["Ġ"], vocab["hell"]]


def test_bytes_to_unicode_is_a_bijection_over_bytes():
    m = bytes_to_unicode()
    assert sorted(m) == list(range(256)) and len(set(m.values())) == 256


def test_requirements_lock_linux_and_windows():
    linux = envinfo.parse_requirements(marker_env={"sys_platform": "linux", "platform_machine": "x86_64"})
    win = envinfo.parse_requirements(marker_env={"sys_platform": "win32", "platform_machine": "AMD64"})
    # 71 packages in the VM report minus pip
    assert len(linux) == 70
    assert linux["torch"] == "2.14.1+cu126" and win["torch"] == "2.14.1+cpu"
    assert "nvidia-cudnn-cu12" in linux and "nvidia-cudnn-cu12" not in win
    assert win["colorama"] == "0.4.6" and "colorama" not in linux
    for name, version in {"transformers": "5.27.1", "tokenizers": "0.23.3", "huggingface-hub": "2.8.0",
                          "datasets": "5.2.0", "numpy": "2.6.0", "safetensors": "0.8.0"}.items():
        assert linux[name] == win[name] == version


def test_torch_wheels_are_hash_pinned():
    text = (envinfo.REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    torch_lines = [l for l in text.splitlines() if l.startswith("torch @")]
    assert len(torch_lines) == 2 and all("#sha256=" in l for l in torch_lines)
    assert any("75727245346d8f92224a860bf40c56bd681edcfa0456d01d7dfcb0bf6f0cf86c" in l for l in torch_lines)


def test_code_revision_hashes_sources():
    rev = envinfo.code_revision()
    assert len(rev["code_sha256"]) == 64


def test_check_env_fails_on_mismatch_and_smoke_has_no_override(monkeypatch, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("check_env_cli", envinfo.REPO_ROOT / "scripts" / "check_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(envinfo, "parse_requirements", lambda *a, **k: {"numpy": "0.0.1"})
    assert mod.main([]) == 1
    assert "MISMATCH" in capsys.readouterr().out
    smoke = (envinfo.REPO_ROOT / "scripts" / "smoke.py").read_text(encoding="utf-8")
    assert '_script("check_env").main([])' in smoke and "--warn-only" not in smoke

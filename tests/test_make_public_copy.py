"""Tests for scripts/make_public_copy.py allow-list and safety audit."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_make_public_copy():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "make_public_copy.py"
    spec = importlib.util.spec_from_file_location("make_public_copy_mod", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _populate_fake_repo(root: Path) -> None:
    # Allow-listed dirs
    (root / "src" / "inforce").mkdir(parents=True)
    (root / "src" / "inforce" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "inforce" / "__pycache__").mkdir()
    (root / "src" / "inforce" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (root / "src" / "inforce.egg-info").mkdir()
    (root / "src" / "inforce.egg-info" / "PKG-INFO").write_text("info", encoding="utf-8")
    (root / "unseen_corpus").mkdir()
    (root / "unseen_corpus" / "corpus.json").write_text("{}", encoding="utf-8")
    (root / "third_corpus").mkdir()
    (root / "third_corpus" / "corpus.json").write_text("{}", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_ok.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (root / "scripts").mkdir()
    (root / "scripts" / "helper.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "demo").mkdir()
    (root / "demo" / "index.html").write_text("<html><body>demo</body></html>", encoding="utf-8")
    (root / "synth_corpus").mkdir()
    (root / "synth_corpus" / "corpus.json").write_text("{}", encoding="utf-8")
    (root / "results").mkdir()
    (root / "results" / "eval_results.md").write_text("# Results\n", encoding="utf-8")

    # Allow-listed files
    (root / "eval.py").write_text("print('eval')\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'inforce'\n", encoding="utf-8")
    (root / "README.md").write_text("# README\n", encoding="utf-8")
    (root / "DATA_LICENSES.md").write_text("# Licences\n", encoding="utf-8")
    (root / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (root / "docs").mkdir()
    (root / "docs" / "WRITEUP.md").write_text("# Writeup\n", encoding="utf-8")
    (root / "docs" / "BENCHMARK_REPORT.md").write_text("# Internal report\n", encoding="utf-8")
    (root / "cache").mkdir()
    (root / "cache" / "recorded_cache.json").write_text('{"meta": {}, "readers": {}}', encoding="utf-8")
    (root / "cache" / "demo_cache.json").write_text("{}", encoding="utf-8")

    # Excluded / sensitive dirs & files
    (root / "data" / "rbi_probe").mkdir(parents=True)
    (root / "data" / "rbi_probe" / "rbi_13799.html").write_text("secret rbi", encoding="utf-8")
    (root / "probe").mkdir()
    (root / "probe" / "notes.txt").write_text("internal", encoding="utf-8")
    (root / "probe" / "kaggle").mkdir(parents=True)
    (root / "probe" / "kaggle" / "try_your_own.ipynb").write_text(
        '{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}',
        encoding="utf-8",
    )
    (root / "briefs").mkdir()
    (root / "briefs" / "AG-08.md").write_text("brief", encoding="utf-8")
    (root / "kaggle.json").write_text('{"key": "secret"}', encoding="utf-8")


def test_make_public_copy_copies_only_allowlist_and_excludes_sensitive(tmp_path: Path) -> None:
    mod = _load_make_public_copy()
    repo = tmp_path / "repo"
    _populate_fake_repo(repo)
    dest = repo / "dist_public"

    stats = mod.make_public_copy(source_root=repo, dest_dir=dest)
    assert stats["files"] > 0

    # Included
    assert (dest / "src" / "inforce" / "__init__.py").exists()
    assert (dest / "tests" / "test_ok.py").exists()
    assert (dest / "scripts" / "helper.py").exists()
    assert (dest / "eval.py").exists()
    assert (dest / "pyproject.toml").exists()
    assert (dest / "README.md").exists()
    assert (dest / "DATA_LICENSES.md").exists()
    assert (dest / "LICENSE").exists()
    assert (dest / "docs" / "WRITEUP.md").exists()
    assert (dest / "demo" / "index.html").exists()
    assert (dest / "synth_corpus" / "corpus.json").exists()
    assert (dest / "cache" / "recorded_cache.json").exists()
    assert (dest / "results" / "eval_results.md").exists()
    assert (dest / "notebooks" / "try_your_own.ipynb").exists()

    # Excluded
    assert not (dest / "data").exists()
    assert not (dest / "probe").exists()
    assert not (dest / "briefs").exists()
    assert not (dest / "kaggle.json").exists()
    assert not (dest / "docs" / "BENCHMARK_REPORT.md").exists()
    assert not (dest / "cache" / "demo_cache.json").exists()
    assert not (dest / "src" / "inforce" / "__pycache__").exists()
    assert not (dest / "src" / "inforce.egg-info").exists()


def test_make_public_copy_audit_rejects_leaked_token_or_rbi_file(tmp_path: Path) -> None:
    mod = _load_make_public_copy()

    # 1. Secret token leaked inside results/
    repo_tok = tmp_path / "repo_tok"
    _populate_fake_repo(repo_tok)
    fake_hf_tok = "hf_" + ("A" * 24)
    (repo_tok / "results" / "leak.txt").write_text(f"token={fake_hf_tok}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Potential secret token"):
        mod.make_public_copy(source_root=repo_tok, dest_dir=repo_tok / "dist_public")
    assert not (repo_tok / "dist_public").exists()

    # 2. RBI image leaked inside demo/
    repo_rbi = tmp_path / "repo_rbi"
    _populate_fake_repo(repo_rbi)
    (repo_rbi / "demo" / "rbi_13799.png").write_bytes(b"fake png")
    with pytest.raises(RuntimeError, match="Forbidden RBI or credential file"):
        mod.make_public_copy(source_root=repo_rbi, dest_dir=repo_rbi / "dist_public")
    assert not (repo_rbi / "dist_public").exists()


def test_make_public_copy_allows_clean_mmlongbench_runs_and_rejects_text_or_question(tmp_path: Path) -> None:
    mod = _load_make_public_copy()

    # 1. Clean cache/mmlongbench_runs.json is copied and passes audit
    repo_ok = tmp_path / "repo_runs_ok"
    _populate_fake_repo(repo_ok)
    (repo_ok / "cache" / "mmlongbench_runs.json").write_text(
        '{"schema_version": 1, "meta": {"benchmark": "mmlongbench"}, "configs": [{"rows": [{"example_id": "d::q0", "predicted_answer": "42"}]}]}',
        encoding="utf-8",
    )
    dest_ok = repo_ok / "dist_public"
    mod.make_public_copy(source_root=repo_ok, dest_dir=dest_ok)
    assert (dest_ok / "cache" / "mmlongbench_runs.json").is_file()

    # 2. Runs file containing a "text" field fails audit
    repo_text = tmp_path / "repo_runs_text"
    _populate_fake_repo(repo_text)
    (repo_text / "cache" / "mmlongbench_runs.json").write_text(
        '{"configs": [{"rows": [{"example_id": "d::q0", "text": "leaked page text"}]}]}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Forbidden dataset text/question field"):
        mod.make_public_copy(source_root=repo_text, dest_dir=repo_text / "dist_public")
    assert not (repo_text / "dist_public").exists()

    # 3. Runs file containing a "question" field fails audit
    repo_q = tmp_path / "repo_runs_q"
    _populate_fake_repo(repo_q)
    (repo_q / "cache" / "mmlongbench_runs.json").write_text(
        '{"configs": [{"rows": [{"example_id": "d::q0", "question": "leaked question"}]}]}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Forbidden dataset text/question field"):
        mod.make_public_copy(source_root=repo_q, dest_dir=repo_q / "dist_public")
    assert not (repo_q / "dist_public").exists()

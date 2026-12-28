"""Tests for AG-10: dataset-free benchmark runs export, clustered bootstrap, and eval.py --benchmark."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from inforce.answer.patram import make_answer_cache_key
from inforce.benchmarks.bootstrap import paired_cluster_bootstrap_ci
from inforce.benchmarks.mmlongbench import load_mmlongbench_from_json
from inforce.benchmarks.runs import find_forbidden_keys, score_runs_payload
from inforce.benchmarks.score_phase import run_score_phase
from inforce.models import PageText
from inforce.readers.cached import CacheStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_fixture_rows() -> list[dict[str, str]]:
    """Tiny made-up MMLongBench-Doc-shaped fixture across 3 documents."""
    return [
        {
            "doc_id": "Alpha_Doc.pdf",
            "doc_type": "Research report",
            "question": "What is the Alpha target margin?",
            "answer": "18.5%",
            "evidence_pages": "[1]",
            "evidence_sources": "['Chart']",
            "answer_format": "Str",
        },
        {
            "doc_id": "Alpha_Doc.pdf",
            "doc_type": "Research report",
            "question": "What is the Alpha CEO birthday?",
            "answer": "Not answerable",
            "evidence_pages": "[]",
            "evidence_sources": "[]",
            "answer_format": "None",
        },
        {
            "doc_id": "Beta_Guide.pdf",
            "doc_type": "Guidebook",
            "question": "Which port does Beta backup use?",
            "answer": "8443",
            "evidence_pages": "[2]",
            "evidence_sources": "['Table']",
            "answer_format": "Int",
        },
        {
            "doc_id": "Beta_Guide.pdf",
            "doc_type": "Guidebook",
            "question": "How often are Beta keys rotated?",
            "answer": "90 days",
            "evidence_pages": "[1]",
            "evidence_sources": "['Pure-text']",
            "answer_format": "Str",
        },
        {
            "doc_id": "Gamma_Note.pdf",
            "doc_type": "Brochure",
            "question": "What is the Gamma warranty length?",
            "answer": "36 months",
            "evidence_pages": "[1]",
            "evidence_sources": "['Layout']",
            "answer_format": "Str",
        },
    ]


def _build_tiny_cache(tmp_path: Path) -> tuple[Path, Path]:
    """Create a tiny made-up CacheStore JSON with 3 readers + recorded patram_vlm answers."""
    fixture_path = tmp_path / "fixture.json"
    rows = _tiny_fixture_rows()
    fixture_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # patram_markdown reads cleanly; tesseract and docling have noisier text on some pages.
    texts_by_reader: dict[str, dict[str, str]] = {
        "patram_markdown": {
            "Alpha_Doc_p0001": "Alpha target margin is 18.5% for fiscal year 2025.",
            "Alpha_Doc_p0002": "Alpha appendix and glossary.",
            "Beta_Guide_p0001": "Beta keys are rotated every 90 days by policy.",
            "Beta_Guide_p0002": "Beta backup service listens on port 8443.",
            "Gamma_Note_p0001": "Gamma warranty length is 36 months from purchase.",
            "Gamma_Note_p0002": "Gamma regional support offices.",
        },
        "tesseract": {
            "Alpha_Doc_p0001": "A1pha targt mrgn 18.5 percent.",
            "Alpha_Doc_p0002": "Alpha appendix and glossary.",
            "Beta_Guide_p0001": "Beta keys rotated every 90 days.",
            "Beta_Guide_p0002": "Bta bckup srvc port 8443.",
            "Gamma_Note_p0001": "Gmma wrrnty 36 mnths.",
            "Gamma_Note_p0002": "Gamma regional support offices.",
        },
        "docling": {
            "Alpha_Doc_p0001": "Alpha target margin is 18.5%.",
            "Alpha_Doc_p0002": "Alpha appendix.",
            "Beta_Guide_p0001": "Beta keys rotated 90 days.",
            "Beta_Guide_p0002": "Beta backup port 8443.",
            "Gamma_Note_p0001": "Gamma warranty length 36 months.",
            "Gamma_Note_p0002": "Gamma offices.",
        },
    }

    store = CacheStore(
        meta={
            "benchmark": "mmlongbench",
            "simulated": False,
            "seed": 42,
            "model_id": "test/patram",
            "model_revision": "rev-test",
            "config": {
                "readers": ["patram_markdown", "tesseract", "docling"],
                "scopes": ["per_doc", "pooled"],
            },
            "selection": {
                "seed": 42,
                "smoke": False,
                "max_pages": 6,
                "total_pages": 6,
                "num_docs": 3,
                "num_examples": len(rows),
                "selected_doc_ids": ["Alpha_Doc.pdf", "Beta_Guide.pdf", "Gamma_Note.pdf"],
                "selection_rule": "Test fixture selection.",
            },
        }
    )
    for reader_name, page_map in texts_by_reader.items():
        mode = "markdown" if reader_name != "tesseract" else "ocr"
        for pid, text in page_map.items():
            store.put(PageText(page_id=pid, text=text, reader_name=reader_name, mode=mode))

    # Record patram_vlm answers for element chunker across all readers & scopes.
    examples = load_mmlongbench_from_json(fixture_path)
    answers_by_q = {
        "What is the Alpha target margin?": ("18.5%", False),
        "What is the Alpha CEO birthday?": ("not found", True),
        "Which port does Beta backup use?": ("8443", False),
        "How often are Beta keys rotated?": ("90 days", False),
        "What is the Gamma warranty length?": ("36 months", False),
    }
    all_pids = list(texts_by_reader["patram_markdown"].keys())
    for reader_name in ("patram_markdown", "tesseract", "docling"):
        for scope in ("per_doc", "pooled"):
            tag = f"{reader_name}|element|{scope}"
            for ex in examples:
                raw_ans, is_nf = answers_by_q[ex.question]
                # Degrade tesseract answers slightly so delta != 0
                if reader_name == "tesseract" and ex.doc_id == "Gamma_Note.pdf":
                    raw_ans, is_nf = "not found", True
                for pid in all_pids:
                    key = make_answer_cache_key(ex.question, pid, config_tag=tag)
                    store.put_answer(
                        "patram_vlm",
                        key,
                        {
                            "example_id": ex.example_id,
                            "page_id": pid,
                            "raw_answer": raw_ans,
                            "is_not_found": is_nf,
                        },
                    )

    cache_path = tmp_path / "mmlongbench_cache.json"
    store.save(cache_path)
    return cache_path, fixture_path


def test_paired_cluster_bootstrap_resamples_documents_not_questions() -> None:
    # 3 documents, each with 2 questions whose deltas are (+1.0, 0.0) -> doc mean delta = +0.5 for every doc.
    # Document-clustered resampling must have ZERO variance (ci_low == ci_high == 0.5),
    # whereas question-level resampling would produce a wide CI.
    scores_a = {f"d{d}::q{q}": 0.0 for d in range(3) for q in range(2)}
    scores_b = {f"d{d}::q{q}": (1.0 if q == 0 else 0.0) for d in range(3) for q in range(2)}
    clusters = {f"d{d}::q{q}": f"doc_{d}" for d in range(3) for q in range(2)}

    ci = paired_cluster_bootstrap_ci(
        scores_a=scores_a,
        scores_b=scores_b,
        cluster_by_id=clusters,
        metric="anls",
        config_a="baseline",
        config_b="patram_markdown",
        n_resamples=200,
        seed=42,
    )
    assert ci.n_pairs == 6
    assert ci.n_clusters == 3
    assert ci.delta == pytest.approx(0.5)
    assert ci.ci_low == pytest.approx(0.5)
    assert ci.ci_high == pytest.approx(0.5)


def test_export_and_eval_benchmark_runs_end_to_end(tmp_path: Path) -> None:
    cache_path, fixture_path = _build_tiny_cache(tmp_path)
    export_mod = _load_module("export_benchmark_runs_mod", REPO_ROOT / "scripts" / "export_benchmark_runs.py")
    eval_mod = _load_module("eval_mod", REPO_ROOT / "eval.py")

    runs_path = tmp_path / "cache" / "mmlongbench_runs.json"
    rc = export_mod.main([
        "--cache", str(cache_path),
        "--data-path", str(fixture_path),
        "--output", str(runs_path),
        "--chunkers", "page", "element",
        "--answer-chunkers", "element",
        "--scopes", "per_doc", "pooled",
    ])
    assert rc == 0
    assert runs_path.is_file()

    exported: dict[str, Any] = json.loads(runs_path.read_text(encoding="utf-8"))
    # Strict privacy/licence check: no "text" or "question" keys anywhere, and no page/question text leaked.
    assert find_forbidden_keys(exported) == []
    raw_blob = runs_path.read_text(encoding="utf-8")
    assert "What is the Alpha target margin?" not in raw_blob
    assert "Alpha appendix and glossary." not in raw_blob

    ok_cfgs = [c for c in exported["configs"] if c["status"] == "ok"]
    assert len(ok_cfgs) > 0
    sample_row = ok_cfgs[0]["rows"][0]
    assert {
        "example_id",
        "doc_id",
        "retrieved_page_ids",
        "cited_page_id",
        "predicted_answer",
        "abstained",
        "gold_evidence_pages",
        "answerable",
        "scores",
    } <= set(sample_row.keys())
    assert set(sample_row["scores"].keys()) == {"anls", "em", "citation"}

    # Recompute via eval.py --benchmark and verify exact parity with run_score_phase
    out_dir = tmp_path / "results"
    rc_eval = eval_mod.main([
        "--benchmark", str(runs_path),
        "--out-dir", str(out_dir),
        "--bootstrap-resamples", "100",
        "--seed", "42",
    ])
    assert rc_eval == 0
    md_path = out_dir / "mmlongbench.md"
    json_path = out_dir / "mmlongbench.json"
    assert md_path.is_file()
    assert json_path.is_file()

    report_json = json.loads(json_path.read_text(encoding="utf-8"))
    report_md = md_path.read_text(encoding="utf-8")

    # Provenance statement must be present in both JSON and Markdown
    assert "column_provenance" in report_json
    assert "recomputed_from_rows" in report_json["column_provenance"]
    assert "aggregated_from_frozen_per_question_scores" in report_json["column_provenance"]
    assert "frozen" in report_md.lower()
    assert "recomputed" in report_md.lower()

    # Paired bootstrap CIs must compare patram_markdown minus tesseract and minus docling
    # on R@5, MRR, citation, ANLS, clustered by document (3 docs).
    comps = report_json["bootstrap_comparisons"]
    assert len(comps) > 0
    assert {c["metric"] for c in comps} == {"recall_at_5", "mrr", "citation_correct", "anls"}
    assert all(c["config_b"].startswith("patram_markdown|") for c in comps)
    assert all(
        c["config_a"].startswith(("tesseract|", "docling|"))
        for c in comps
    )
    assert all(c["n_clusters"] == 3 for c in comps)
    assert all(c["seed"] == 42 for c in comps)

    # Cross-check recomputed metrics against direct run_score_phase on the same cache
    store = CacheStore.load(cache_path)
    examples = [e.to_benchmark_example() for e in load_mmlongbench_from_json(fixture_path)]
    pages = export_mod._infer_pages_from_cache(store, ["Alpha_Doc.pdf", "Beta_Guide.pdf", "Gamma_Note.pdf"])
    direct_payload, _ = run_score_phase(
        store=store,
        examples=examples,
        pages=pages,
        benchmark="mmlongbench",
        split="all",
        readers=["patram_markdown", "tesseract", "docling"],
        chunkers=["element"],
        scopes=["per_doc", "pooled"],
        answerer_name="patram_vlm",
        top_k=5,
        n_resamples=50,
        seed=42,
    )
    direct_by_name = {c["config_name"]: c["metrics"] for c in direct_payload["configs"]}
    recomp_by_name = {c["config_name"]: c["metrics"] for c in report_json["configs"]}
    for cfg_name, direct_m in direct_by_name.items():
        recomp_m = recomp_by_name[cfg_name]
        for key in ("anls", "exact_match", "recall_at_1", "recall_at_3", "recall_at_5", "mrr", "citation_correctness"):
            assert recomp_m[key] == pytest.approx(direct_m[key], abs=1e-6)
        assert recomp_m["abstention"] == direct_m["abstention"]

    # Determinism check: re-running score_runs_payload with seed=42 yields identical CIs
    again = score_runs_payload(exported, n_resamples=100, seed=42)
    assert again["bootstrap_comparisons"] == report_json["bootstrap_comparisons"]


def test_bare_eval_skips_public_benchmark_cleanly_when_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    eval_mod = _load_module("eval_mod_bare", REPO_ROOT / "eval.py")
    called: list[str] = []

    monkeypatch.setattr(eval_mod, "_run_synthetic_eval", lambda args: called.append("synthetic"))
    monkeypatch.setattr(eval_mod, "DEFAULT_BENCHMARK_RUNS", tmp_path / "missing_runs.json")

    rc = eval_mod.main([])
    assert rc == 0
    assert called == ["synthetic"]
    out = capsys.readouterr().out
    assert "skipping" in out.lower()

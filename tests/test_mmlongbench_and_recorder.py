"""Tests for MMLongBench-Doc loader/scorer and resumable record_gpu answer + benchmark modes."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.benchmarks.mmlongbench import (
    LICENSE_CHECK_NOTE,
    MMLongBenchPrediction,
    anls_score,
    format_mmlongbench_markdown,
    load_mmlongbench_from_json,
    score_mmlongbench,
    select_document_subset,
)
from inforce.models import PageText, Question
from inforce.readers.cached import CacheStore
from inforce.readers.simulated import FakeReader


def _load_record_gpu_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "record_gpu.py"
    spec = importlib.util.spec_from_file_location("record_gpu_ext", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_fake_mmlongbench_fixture(path: Path) -> Path:
    rows = [
        {
            "example_id": "ex1",
            "doc_id": "doc_alpha.pdf",
            "doc_type": "Report",
            "question": "What was the annual revenue?",
            "answer": "USD 42 million",
            "evidence_pages": "[1]",
            "answer_format": "Str",
        },
        {
            "example_id": "ex2",
            "doc_id": "doc_alpha.pdf",
            "doc_type": "Report",
            "question": "What is the CEO's favourite color?",
            "answer": "Not answerable",
            "evidence_pages": "[]",
            "answer_format": "None",
        },
        {
            "example_id": "ex3",
            "doc_id": "doc_beta.pdf",
            "doc_type": "Manual",
            "question": "Which two ports are required?",
            "answer": "443 and 8443",
            "evidence_pages": "[1, 2]",
            "answer_format": "List",
        },
        {
            "example_id": "ex4",
            "doc_id": "doc_gamma.pdf",
            "doc_type": "Brochure",
            "question": "What is the warranty period?",
            "answer": "24 months",
            "evidence_pages": "[1]",
            "answer_format": "Str",
        },
    ]
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return path


def test_mmlongbench_loader_subset_and_scorer(tmp_path: Path) -> None:
    fixture = _write_fake_mmlongbench_fixture(tmp_path / "tiny_mmlongbench.json")
    examples = load_mmlongbench_from_json(fixture)
    assert len(examples) == 4
    assert "check" in LICENSE_CHECK_NOTE.lower()
    assert "yubo2333/MMLongBench-Doc" in LICENSE_CHECK_NOTE

    # Document-level subsetting is deterministic by seed and keeps all questions of chosen docs
    sub_a = select_document_subset(examples, limit=2, seed=42)
    sub_b = select_document_subset(examples, limit=2, seed=42)
    assert sub_a == sub_b
    assert len({e.doc_id for e in sub_a}) == 2
    if any(e.doc_id == "doc_alpha.pdf" for e in sub_a):
        assert sum(1 for e in sub_a if e.doc_id == "doc_alpha.pdf") == 2

    # ANLS unit checks
    assert anls_score("USD 42 million", "USD 42 million") == pytest.approx(1.0)
    assert 0.5 <= anls_score("USD 42 millon", "USD 42 million") < 1.0
    assert anls_score("totally unrelated text", "USD 42 million") == 0.0
    assert anls_score("not found", "Not answerable", is_unanswerable=True) == 1.0
    assert anls_score("Blue", "Not answerable", is_unanswerable=True) == 0.0

    preds = [
        MMLongBenchPrediction("ex1", "USD 42 million", (("doc_alpha.pdf", 1),)),
        MMLongBenchPrediction("ex2", "not found", (), is_not_found=True),
        MMLongBenchPrediction("ex3", "443 and 8443", (("doc_beta.pdf", 1),)),  # 1 of 2 evidence pages
        MMLongBenchPrediction("ex4", "wrong", (("doc_gamma.pdf", 3),)),
    ]
    metrics = score_mmlongbench(examples, preds, top_k=5)
    assert metrics.total == 4
    assert metrics.anls == pytest.approx(3.0 / 4.0)
    assert metrics.answerable_anls == pytest.approx(2.0 / 3.0)
    assert metrics.evidence_page_recall_at_k == pytest.approx((1.0 + 0.5 + 0.0) / 3.0)
    assert metrics.not_found_acc.successes == 1 and metrics.not_found_acc.total == 1
    md = format_mmlongbench_markdown(metrics)
    assert "Evidence Page Recall@k" in md
    assert "yubo2333/MMLongBench-Doc" in md


def test_record_gpu_resumes_answers_and_benchmark_subset(tmp_path: Path) -> None:
    mod = _load_record_gpu_module()

    # 1. Resumable answer recording over a tiny corpus
    corpus = {
        "circulars": [{"circular_no": "ORG/2025/DOC/001", "page_ids": ["p1"]}],
        "pages": [{"page_id": "p1", "page_num": 1, "image_path": "p1.png"}],
    }
    Image.new("RGB", (640, 820), color=(255, 255, 255)).save(tmp_path / "p1.png")
    cache_path = tmp_path / "rec.json"
    store = CacheStore()
    store.put(
        PageText(
            page_id="p1",
            reader_name="fake_reader",
            text="Ref. No.: ORG/2025/DOC/001\nDate: 2025-01-01\nAnnual fee: EUR 50.\nGrace period: 15 days.",
        )
    )
    store.save(cache_path)

    questions = [
        Question("q1", "What is the annual fee?", "current", "EUR 50", "ORG/2025/DOC/001", 1),
        Question("q2", "What is the grace period?", "current", "15 days", "ORG/2025/DOC/001", 1),
    ]
    ans = ExtractiveBaselineAnswerer()
    a1 = mod.record_answers(
        ans, corpus, questions, tmp_path, cache_path, ["fake_reader"], chunkers=["page"], limit=1
    )
    assert a1 == {"recorded": 1, "skipped": 0, "errors": 0}
    a2 = mod.record_answers(
        ans, corpus, questions, tmp_path, cache_path, ["fake_reader"], chunkers=["page"]
    )
    assert a2 == {"recorded": 1, "skipped": 1, "errors": 0}

    # 2. Resumable MMLongBench-Doc subset recording (pages + answers)
    fixture = _write_fake_mmlongbench_fixture(tmp_path / "mm.json")
    examples = load_mmlongbench_from_json(fixture)
    pages_dir = tmp_path / "mm_pages"
    pages_dir.mkdir()
    for fname in ("doc_alpha_p01.png", "doc_beta_p01.png", "doc_beta_p02.png", "doc_gamma_p01.png"):
        Image.new("RGB", (400, 500), color=(255, 255, 255)).save(pages_dir / fname)

    fake_reader = FakeReader(
        {
            "doc_alpha_p01": "Annual revenue: USD 42 million.",
            "doc_beta_p01": "Required port: 443.",
            "doc_beta_p02": "Backup required port: 8443.",
            "doc_gamma_p01": "Warranty period: 24 months.",
        },
        name="fake_patram_md",
    )
    bench_cache = tmp_path / "bench_cache.json"
    b1 = mod.record_benchmark_subset(
        examples=examples,
        pages_dir=pages_dir,
        readers=[fake_reader],
        answerer=ans,
        cache_path=bench_cache,
        limit_docs=2,
        seed=42,
    )
    assert b1["num_docs"] == 2
    assert b1["pages"]["recorded"] >= 2
    assert b1["answers"]["recorded"] == b1["num_examples"]

    # Second run skips everything already recorded
    b2 = mod.record_benchmark_subset(
        examples=examples,
        pages_dir=pages_dir,
        readers=[fake_reader],
        answerer=ans,
        cache_path=bench_cache,
        limit_docs=2,
        seed=42,
    )
    assert b2["pages"]["recorded"] == 0 and b2["pages"]["skipped"] == b1["pages"]["recorded"]
    assert b2["answers"]["recorded"] == 0 and b2["answers"]["skipped"] == b1["answers"]["recorded"]

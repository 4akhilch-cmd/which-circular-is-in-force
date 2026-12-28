"""Tests for Track-2 benchmark metrics, paired bootstrap 95% CIs, and failure analysis."""

from __future__ import annotations

import pytest

from inforce.benchmarks.bootstrap import compare_configs_bootstrap, paired_bootstrap_ci
from inforce.benchmarks.common import BenchmarkExample, BenchmarkPrediction
from inforce.benchmarks.failure_analysis import analyze_failures, format_failure_report_markdown
from inforce.benchmarks.metrics import (
    exact_match_score,
    page_recall_at_k,
    reciprocal_rank,
    score_benchmark,
)


def test_exact_match_recall_at_k_and_mrr() -> None:
    assert exact_match_score("INR 75,000!", ["inr 75 000", "75000"]) == 1.0
    assert exact_match_score("not found", ["Not answerable"], is_unanswerable=True) == 1.0
    assert exact_match_score("INR 50", ["Not answerable"], is_unanswerable=True) == 0.0

    # Repeated chunks from same page deduplicated; wrong doc page does NOT count
    hits = (("other_doc", 1), ("doc_a", 2), ("doc_a", 2), ("doc_a", 3))
    assert page_recall_at_k("doc_a", (3,), hits, k=1) == 0.0
    assert page_recall_at_k("doc_a", (3,), hits, k=3) == 1.0  # rank 3 after dedup!
    assert reciprocal_rank("doc_a", (3,), hits) == pytest.approx(1.0 / 3.0)


def test_score_benchmark_abstention_precision_recall_and_citations() -> None:
    examples = [
        BenchmarkExample("e1", "d1", "Q1?", ("42",), (1,)),
        BenchmarkExample("e2", "d1", "Q2?", ("99",), (2,)),
        BenchmarkExample("e3", "d2", "Q3?", ("Not answerable",), (), is_unanswerable=True),
        BenchmarkExample("e4", "d2", "Q4?", ("Not answerable",), (), is_unanswerable=True),
    ]
    preds = [
        BenchmarkPrediction("e1", "42", (("d1", 1),), (("d1", 1),), False),  # correct + cit ok
        BenchmarkPrediction("e2", "not found", (("d1", 2),), (), True),      # FP abstention
        BenchmarkPrediction("e3", "not found", (), (), True),                # TP abstention
        BenchmarkPrediction("e4", "hallucinated", (("d2", 1),), (("d2", 1),), False),  # FN abstention
    ]
    m = score_benchmark(examples, preds)
    assert m.total == 4 and m.answerable_total == 2 and m.unanswerable_total == 2
    assert m.exact_match == pytest.approx(0.5)
    assert m.anls == pytest.approx(0.5)
    assert m.recall_at_1 == pytest.approx(1.0)
    assert m.mrr == pytest.approx(1.0)
    assert m.citation_correctness == pytest.approx(0.5)  # e1 + e3
    assert m.abstention.tp == 1 and m.abstention.fp == 1 and m.abstention.fn == 1
    assert m.abstention.precision == pytest.approx(0.5)
    assert m.abstention.recall == pytest.approx(0.5)


def test_paired_bootstrap_ci_deterministic_and_directional() -> None:
    scores_a = {f"q{i}": 0.0 for i in range(20)}
    scores_b = {f"q{i}": (1.0 if i < 16 else 0.0) for i in range(20)}
    ci1 = paired_bootstrap_ci(scores_a, scores_b, "anls", "cfg_a", "cfg_b", n_resamples=500, seed=42)
    ci2 = paired_bootstrap_ci(scores_a, scores_b, "anls", "cfg_a", "cfg_b", n_resamples=500, seed=42)
    assert ci1 == ci2
    assert ci1.n_pairs == 20
    assert ci1.delta == pytest.approx(0.8)
    assert ci1.ci_low > 0.5 and ci1.ci_high <= 1.0

    # Identical configs yield exact 0 delta and [0, 0] CI
    ci_zero = paired_bootstrap_ci(scores_b, scores_b, "anls", "b", "b", n_resamples=200, seed=42)
    assert ci_zero.delta == 0.0 and ci_zero.ci_low == 0.0 and ci_zero.ci_high == 0.0

    exs = [BenchmarkExample(f"q{i}", "d1", f"Q{i}", ("yes",), (1,)) for i in range(6)]
    m_a = score_benchmark(exs, [BenchmarkPrediction(f"q{i}", "no", (("d1", 2),), (("d1", 2),)) for i in range(6)])
    m_b = score_benchmark(exs, [BenchmarkPrediction(f"q{i}", "yes", (("d1", 1),), (("d1", 1),)) for i in range(6)])
    comp = compare_configs_bootstrap("A", m_a, "B", m_b, n_resamples=200, seed=42)
    assert {c.metric for c in comp} >= {"anls", "exact_match", "recall_at_1", "recall_at_5", "mrr", "citation_correct"}


def test_failure_analysis_attributes_read_retrieve_answer() -> None:
    examples = [
        BenchmarkExample("q_ok", "d1", "Revenue?", ("USD 42 million",), (1,)),
        BenchmarkExample("q_read", "d1", "Port?", ("8443",), (2,)),
        BenchmarkExample("q_ret", "d2", "Warranty?", ("24 months",), (1,)),
        BenchmarkExample("q_ans", "d2", "Fee?", ("EUR 50",), (2,)),
        BenchmarkExample("q_unans", "d2", "CEO dog?", ("Not answerable",), (), is_unanswerable=True),
    ]
    page_texts = {
        ("d1", 1): "Annual revenue: USD 42 million.",
        ("d1", 2): "Garbled OCR noise without the number.",  # missing 8443 -> read failure
        ("d2", 1): "Standard warranty period is 24 months.",  # present, but retrieval misses -> retrieve failure
        ("d2", 2): "Processing fee is EUR 50.",               # present & retrieved, wrong answer -> answer failure
    }
    preds = [
        BenchmarkPrediction("q_ok", "USD 42 million", (("d1", 1),), (("d1", 1),)),
        BenchmarkPrediction("q_read", "not found", (("d1", 2),), (), True),
        BenchmarkPrediction("q_ret", "no coverage", (("d2", 2),), (("d2", 2),)),
        BenchmarkPrediction("q_ans", "USD 99999", (("d2", 2),), (("d2", 2),)),
        BenchmarkPrediction("q_unans", "Max", (("d2", 1),), (("d2", 1),)),
    ]
    report = analyze_failures("test_cfg", examples, preds, page_texts, top_k=5)
    by_id = {item.example_id: item for item in report.items}
    assert by_id["q_ok"].stage == "ok"
    assert by_id["q_read"].stage == "read"
    assert by_id["q_ret"].stage == "retrieve"
    assert by_id["q_ans"].stage == "answer"
    assert by_id["q_unans"].stage == "answer"
    assert report.stage_counts == {"ok": 1, "read": 1, "retrieve": 1, "answer": 2}
    md = format_failure_report_markdown(report)
    assert "Read failures: **1**" in md and "Retrieve failures: **1**" in md and "Answer failures: **2**" in md

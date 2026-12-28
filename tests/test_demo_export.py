"""Tests for demo/data.js export (including optional MMLongBench-Doc public benchmark panel)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from inforce.eval.demo_export import export_demo_bundle
from inforce.eval.metrics import EvalRow, MetricCI
from inforce.models import AnswerResult, Citation, PageText, Question
from inforce.readers.cached import CacheStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def _minimal_eval_output() -> dict[str, Any]:
    q = Question(
        question_id="q01",
        question="What is the current reserve ratio?",
        qtype="current",
        as_of=None,
        gold_answer="18.0%",
        gold_circular="MFCA/2025/02",
        gold_page=1,
        degradation_tier="clean",
    )
    off_res = AnswerResult(
        answer="15.0%",
        evidence="Old reserve ratio is 15.0%.",
        citations=[],
        source_circular="MFCA/2023/01",
        source_status="superseded",
        is_not_found=False,
    )
    on_cit = Citation(circular_no="MFCA/2025/02", page_num=1, page_id="MFCA_2025_02_p1")
    on_res = AnswerResult(
        answer="18.0%",
        evidence="Current reserve ratio is 18.0%.",
        citations=(on_cit,),
        source_circular="MFCA/2025/02",
        source_status="current",
        is_not_found=False,
    )
    store = CacheStore()
    store.put(
        PageText(
            page_id="MFCA_2025_02_p1",
            text="```markdown\n# MFCA/2025/02\nCurrent reserve ratio is 18.0%.\n```",
            reader_name="patram_markdown",
        )
    )
    store.put(
        PageText(
            page_id="MFCA_2025_02_p1",
            text="MFCA/2025/02\nCurrent reserve ratio is 18.0%.",
            reader_name="tesseract",
        )
    )
    rows = [
        EvalRow(
            reader="patram_markdown",
            chunker="page",
            status_filter=True,
            top_k=5,
            answer_acc=MetricCI.from_counts(87, 120),
            stale_rate=MetricCI.from_counts(6, 102),
            citation_acc=MetricCI.from_counts(88, 120),
            recall_at_k=MetricCI.from_counts(100, 120),
            not_found_acc=MetricCI.from_counts(15, 18),
            quality_gate=False,
            answered_wrong_rate=MetricCI.from_counts(33, 120),
        ),
        EvalRow(
            reader="patram_markdown",
            chunker="page",
            status_filter=False,
            top_k=5,
            answer_acc=MetricCI.from_counts(33, 120),
            stale_rate=MetricCI.from_counts(67, 102),
            citation_acc=MetricCI.from_counts(32, 120),
            recall_at_k=MetricCI.from_counts(90, 120),
            not_found_acc=MetricCI.from_counts(10, 18),
            quality_gate=False,
            answered_wrong_rate=MetricCI.from_counts(87, 120),
        ),
    ]
    return {
        "meta": {"simulated_cache": False, "top_k": 5},
        "rows": rows,
        "showcase": {
            "reader": "patram_markdown",
            "chunker": "page",
            "filter_off": [(q, [], off_res)],
            "filter_on": [(q, [], on_res)],
            "chain": None,
            "corpus_pages": {},
            "corpus_seed": 42,
            "cache_store": store,
        },
    }


def _parse_data_js(js_path: Path) -> dict[str, Any]:
    raw = js_path.read_text(encoding="utf-8").strip()
    prefix = "window.INFORCE_DEMO_DATA = "
    assert raw.startswith(prefix)
    assert raw.endswith(";")
    return json.loads(raw[len(prefix) : -1])


def _sample_mmlongbench_json(*, simulated: bool = False) -> dict[str, Any]:
    """Build a results/mmlongbench.json payload matching src/inforce/benchmarks/runs.py."""
    return {
        "benchmark": "mmlongbench",
        "split": "all",
        "seed": 42,
        "bootstrap_resamples": 1000,
        "bootstrap_unit": "document",
        "n_examples": 60,
        "n_docs": 10,
        "simulated": simulated,
        "configs": [
            # Noise config that must NOT be picked (wrong scope / answerer)
            {
                "config_name": "patram_markdown|element|pooled|bm25|extractive_baseline",
                "reader": "patram_markdown",
                "chunker": "element",
                "scope": "pooled",
                "retrieval": "bm25",
                "answerer": "extractive_baseline",
                "status": "ok",
                "metrics": {
                    "recall_at_5": 0.111,
                    "citation_correctness": 0.111,
                    "anls": 0.111,
                },
            },
            # Target slice: chunker=element, scope=per_doc, answerer=patram_vlm
            {
                "config_name": "patram_markdown|element|per_doc|bm25|patram_vlm",
                "reader": "patram_markdown",
                "chunker": "element",
                "scope": "per_doc",
                "retrieval": "bm25",
                "answerer": "patram_vlm",
                "status": "ok",
                "metrics": {
                    "recall_at_5": 0.75,
                    "citation_correctness": 0.65,
                    "anls": 0.525,
                },
            },
            {
                "config_name": "tesseract|element|per_doc|bm25|patram_vlm",
                "reader": "tesseract",
                "chunker": "element",
                "scope": "per_doc",
                "retrieval": "bm25",
                "answerer": "patram_vlm",
                "status": "ok",
                "metrics": {
                    "recall_at_5": 0.60,
                    "citation_correctness": 0.50,
                    "anls": 0.40,
                },
            },
            {
                "config_name": "docling|element|per_doc|bm25|patram_vlm",
                "reader": "docling",
                "chunker": "element",
                "scope": "per_doc",
                "retrieval": "bm25",
                "answerer": "patram_vlm",
                "status": "ok",
                "metrics": {
                    "recall_at_5": 0.68,
                    "citation_correctness": 0.58,
                    "anls": 0.46,
                },
            },
        ],
        "bootstrap_comparisons": [
            {
                "metric": "recall_at_5",
                "config_a": "tesseract|element|per_doc|bm25|patram_vlm",
                "config_b": "patram_markdown|element|per_doc|bm25|patram_vlm",
                "delta": 0.15,
                "ci_low": 0.05,
                "ci_high": 0.25,
            },
            {
                "metric": "anls",
                "config_a": "tesseract|element|per_doc|bm25|patram_vlm",
                "config_b": "patram_markdown|element|per_doc|bm25|patram_vlm",
                "delta": 0.012,
                "ci_low": -0.02,
                "ci_high": 0.044,
            },
        ],
    }


def test_export_demo_bundle_without_mmlongbench_json(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    js_path = export_demo_bundle(_minimal_eval_output(), demo_dir)
    payload = _parse_data_js(js_path)

    assert payload["public_benchmark"] is None
    labels = [r["label"] for r in payload["headline_metrics"]]
    assert "Patram 1.5 (Markdown) - In-force search" in labels
    assert "Patram 1.5 (Markdown) - Plain search" in labels
    assert all("filter ON" not in lbl and "filter OFF" not in lbl for lbl in labels)
    assert all("\u2014" not in lbl for lbl in labels)

    ex = payload["examples"][0]
    assert ex["page_reads"]["patram"] == "# MFCA/2025/02\nCurrent reserve ratio is 18.0%."
    assert ex["page_reads"]["tesseract"] == "MFCA/2025/02\nCurrent reserve ratio is 18.0%."
    assert "```" not in ex["page_reads"]["patram"]


def test_export_demo_bundle_with_mmlongbench_json(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    bench_path = results_dir / "mmlongbench.json"
    bench_path.write_text(json.dumps(_sample_mmlongbench_json(), indent=2), encoding="utf-8")

    demo_dir = tmp_path / "demo"
    js_path = export_demo_bundle(_minimal_eval_output(), demo_dir)
    payload = _parse_data_js(js_path)

    pb = payload["public_benchmark"]
    assert pb is not None
    assert pb["n_questions"] == 60
    assert pb["n_docs"] == 10
    assert pb["chunker"] == "element"
    assert pb["scope"] == "per_doc"
    assert pb["answerer"] == "patram_vlm"
    assert [r["label"] for r in pb["rows"]] == ["Patram 1.5", "Tesseract", "Docling"]
    assert pb["rows"][0]["recall_at_5"] == 75.0
    assert pb["rows"][0]["citation_correctness"] == 65.0
    assert pb["rows"][0]["anls"] == 52.5
    assert pb["rows"][1]["recall_at_5"] == 60.0
    assert pb["rows"][2]["anls"] == 46.0
    assert pb["finding"] == (
        "Patram finds more of the needed pages in its top 5 than Tesseract, "
        "by 15.0 points (95% range 5.0 to 25.0). "
        "The answer-score gap (1.2 points) is too small to count."
    )


def test_export_demo_bundle_with_real_mmlongbench_json(tmp_path: Path) -> None:
    real_bench = REPO_ROOT / "results" / "mmlongbench.json"
    if not real_bench.is_file():
        return
    js_path = export_demo_bundle(
        _minimal_eval_output(),
        tmp_path / "demo",
        benchmark_json_path=real_bench,
    )
    payload = _parse_data_js(js_path)
    pb = payload["public_benchmark"]
    assert pb is not None
    assert pb["finding"] == (
        "Patram finds more of the needed pages in its top 5 than Tesseract, "
        "by 9.2 points (95% range 3.4 to 16.0). "
        "The answer-score gap (2.8 points) is too small to count."
    )


def test_export_demo_bundle_skips_simulated_mmlongbench_json(tmp_path: Path) -> None:
    bench_path = tmp_path / "mmlongbench.json"
    bench_path.write_text(json.dumps(_sample_mmlongbench_json(simulated=True)), encoding="utf-8")

    js_path = export_demo_bundle(
        _minimal_eval_output(),
        tmp_path / "demo",
        benchmark_json_path=bench_path,
    )
    payload = _parse_data_js(js_path)
    assert payload["public_benchmark"] is None


def test_demo_html_styling_jargon_and_public_benchmark_panel() -> None:
    html = (REPO_ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    assert "#05539c" in html
    assert "font-size: 16px" in html
    assert "Ask the circulars" in html
    assert "On this date (optional)" in html
    assert "To run without a GPU, this page picks the answer with a simple rule." in html
    assert "Showing recorded examples. The live question box works on the hosted demo." in html
    assert "What Patram 1.5 read" in html
    assert "What Tesseract read" in html
    assert "Which circular replaced which" in html
    assert "Found from the wording Patram read, oldest to newest." in html
    assert "Real Patram 1.5 and Tesseract readings." in html
    assert "Same search and same answer writer for all three." in html
    assert "Link replacements" in html
    assert "Reader and search" in html
    assert "Correct answers" in html
    assert "Outdated answers" in html
    assert "Correct citation" in html
    assert "Wrong answers" in html
    assert "WRONG · OUTDATED" in html
    assert "KNOWN FAILURE" in html
    assert 'id="public-benchmark-panel"' in html
    assert "On a public benchmark, one document at a time" in html
    assert "MMLongBench-Doc" in html
    assert "Needed pages found in top 5" in html
    assert "Answer score (ANLS)" in html
    assert "Correct answer:" in html

    # No innerHTML and no em dashes in HTML
    assert "innerHTML" not in html
    assert "\u2014" not in html
    assert "&mdash;" not in html

    # Forbidden jargon must not appear in visible HTML
    for forbidden in (
        "WRONG · STALE",
        "HONEST FAILURE",
        "Honest failure",
        "honest failure",
        "Answer Acc",
        "Citation Acc",
        "Wrong Rate",
        "Configuration",
        "Superseded",
        "Supersession timeline",
        "Supersession parse",
        "scan tier:",
        "gate OFF",
        "Stale Rate",
        "Plain search (filter OFF)",
        "In-force search (filter ON)",
        "· Gold:",
    ):
        assert forbidden not in html, f"Forbidden text found in demo/index.html: {forbidden!r}"

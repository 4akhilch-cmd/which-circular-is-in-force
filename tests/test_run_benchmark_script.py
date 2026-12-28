"""End-to-end tests for scripts/run_benchmark.py (read/score phases, not_run, no-sim, pooled, Hindi)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

from inforce.benchmarks.common import BenchmarkExample, BenchmarkPage
from inforce.benchmarks.report import format_benchmark_markdown
from inforce.benchmarks.runner import assert_not_simulated_cache, run_read_phase
from inforce.benchmarks.score_phase import run_score_phase
from inforce.models import PageText
from inforce.readers.base import ModelLoadError, PageImageInput, Reader
from inforce.readers.cached import CacheStore
from inforce.readers.docling import DoclingReader


def _load_run_benchmark_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_benchmark_ext", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _StubReader(Reader):
    def __init__(self, name: str, texts: dict[str, str], prompt: str = "") -> None:
        self.name = name
        self.mode = "markdown"
        self.prompt = prompt
        self._texts = texts
        self.calls = 0

    def read(self, page_image: PageImageInput, **kwargs) -> PageText:
        self.calls += 1
        pid = str(kwargs["page_id"])
        return PageText(page_id=pid, text=self._texts[pid], reader_name=self.name, mode=self.mode)


def _build_fixture_dataset(tmp_path: Path) -> tuple[list[BenchmarkExample], list[BenchmarkPage], Path]:
    pdir = tmp_path / "pages"
    pdir.mkdir()
    pages: list[BenchmarkPage] = []
    for doc_id, n_pages in (("d1", 2), ("d2", 2), ("d3", 1), ("d4", 1)):
        for pn in range(1, n_pages + 1):
            pid = f"{doc_id}_p{pn:02d}"
            img = pdir / f"{pid}.png"
            Image.new("RGB", (80, 80), color=(255, 255, 255)).save(img)
            pages.append(BenchmarkPage(doc_id, pid, pn, str(img), title=doc_id))

    rows = [
        {"questionId": "q1", "doc_id": "d1", "question": "What is the annual revenue?", "answers": ["USD 42 million"], "answer_page": 1, "page_images": [str(pdir / "d1_p01.png"), str(pdir / "d1_p02.png")]},
        {"questionId": "q2", "doc_id": "d2", "question": "What is the warranty period?", "answers": ["24 months"], "answer_page": 2, "page_images": [str(pdir / "d2_p01.png"), str(pdir / "d2_p02.png")]},
        {"questionId": "q3", "doc_id": "d3", "question": "What is the annual fee?", "answers": ["EUR 50"], "answer_page": 1, "page_images": [str(pdir / "d3_p01.png")]},
        {"questionId": "q4", "doc_id": "d4", "question": "What is the CEO dog name?", "answers": ["Not answerable"], "answer_page": 1, "page_images": [str(pdir / "d4_p01.png")]},
    ]
    fixture_path = tmp_path / "mp_fixture.json"
    fixture_path.write_text(json.dumps(rows), encoding="utf-8")
    examples = [
        BenchmarkExample("q1", "d1", "What is the annual revenue?", ("USD 42 million",), (1,), "2_4_pages"),
        BenchmarkExample("q2", "d2", "What is the warranty period?", ("24 months",), (2,), "2_4_pages"),
        BenchmarkExample("q3", "d3", "What is the annual fee?", ("EUR 50",), (1,), "1_page"),
        BenchmarkExample("q4", "d4", "What is the CEO dog name?", ("Not answerable",), (), "1_page", is_unanswerable=True),
    ]
    return examples, pages, fixture_path


def test_read_phase_resumable_raw_output_and_missing_docling_not_run(tmp_path: Path) -> None:
    examples, pages, _ = _build_fixture_dataset(tmp_path)
    texts = {
        "d1_p01": "Annual revenue: USD 42 million.", "d1_p02": "Appendix notes.",
        "d2_p01": "Introduction.", "d2_p02": "Warranty period: 24 months.",
        "d3_p01": "Annual fee: EUR 50.", "d4_p01": "Office address: Mumbai.",
    }
    good = _StubReader("patram_markdown", texts, prompt="Parse this document to Markdown.")
    cache_path = tmp_path / "bench_cache.json"

    s1 = run_read_phase([good, DoclingReader()], pages, cache_path, "mp_docvqa", 42, "Patram-7B", "rev-abc123", {"limit_docs": 4})
    assert s1["patram_markdown"]["recorded"] == 6 and good.calls == 6 and s1["docling"]["status"] == "not_run"

    s2 = run_read_phase([good], pages, cache_path, "mp_docvqa", 42, "Patram-7B", "rev-abc123", {"limit_docs": 4})
    assert s2["patram_markdown"]["recorded"] == 0 and s2["patram_markdown"]["skipped"] == 6 and good.calls == 6

    store = CacheStore.load(cache_path)
    assert store.meta["simulated"] is False and store.meta["model_revision"] == "rev-abc123"
    assert store.meta["prompts"]["patram_markdown"] == "Parse this document to Markdown."
    assert store.meta["reader_status"]["docling"]["status"] == "not_run"
    assert store.get("patram_markdown", "d1_p01").metadata["raw_output"] == "Annual revenue: USD 42 million."

    payload, fail_obj = run_score_phase(
        store, examples, pages, "mp_docvqa", "all",
        readers=["patram_markdown", "docling"], chunkers=["page", "element"], scopes=["per_doc", "pooled"],
        hindi_questions={"q1": "वार्षिक राजस्व क्या है?", "q3": "वार्षिक शुल्क क्या है?"},
        n_resamples=100, seed=42,
    )
    by_reader = {r["reader"]: r for r in payload["configs"]}
    assert by_reader["patram_markdown"]["status"] == "ok" and by_reader["docling"]["status"] == "not_run"
    assert payload["hindi_paired"]["status"] == "ok" and payload["hindi_paired"]["n_paired"] == 2
    assert payload["bootstrap_comparisons"] and fail_obj is not None
    md = format_benchmark_markdown(payload, fail_obj)
    assert "*not run*" in md and "Paired Hindi Question Gap" in md and "Failure Analysis" in md


def test_score_phase_refuses_simulated_cache() -> None:
    sim_store = CacheStore(meta={"simulated": True})
    with pytest.raises(ValueError, match="simulated"):
        assert_not_simulated_cache(sim_store)

    sim_reader_store = CacheStore(meta={"simulated": False})
    sim_reader_store.put(PageText(page_id="p1", text="hi", reader_name="demo_sim_patram_markdown"))
    with pytest.raises(ValueError, match="simulated"):
        assert_not_simulated_cache(sim_reader_store)


def test_run_benchmark_cli_score_phase_writes_json_and_md(tmp_path: Path) -> None:
    mod = _load_run_benchmark_module()
    _, pages, fixture_path = _build_fixture_dataset(tmp_path)
    cache_path = tmp_path / "cache.json"
    store = CacheStore(meta={"simulated": False, "model_id": "Patram-7B", "model_revision": "rev-1", "prompts": {"patram_markdown": "Parse"}})
    texts = {
        "d1_p01": "Annual revenue: USD 42 million.", "d1_p02": "Notes.",
        "d2_p01": "Intro.", "d2_p02": "Warranty period: 24 months.",
        "d3_p01": "Annual fee: EUR 50.", "d4_p01": "Address: Mumbai.",
    }
    for p in pages:
        store.put(PageText(page_id=p.page_id, text=texts[p.page_id], reader_name="patram_markdown", mode="markdown"))
    store.save(cache_path)

    manifest = tmp_path / "manifest.json"
    results_dir = tmp_path / "results"
    rc = mod.main([
        "--phase", "score", "--benchmark", "mp_docvqa",
        "--data-path", str(fixture_path), "--pages-dir", str(tmp_path / "pages"),
        "--cache", str(cache_path), "--manifest", str(manifest),
        "--results-dir", str(results_dir), "--prefix", "mp_test",
        "--split", "all", "--readers", "patram_markdown", "docling",
        "--chunkers", "fixed", "page", "element", "--scopes", "per_doc", "pooled",
        "--bootstrap-resamples", "50",
    ])
    assert rc == 0
    assert manifest.exists()
    out_json = json.loads((results_dir / "mp_test.json").read_text(encoding="utf-8"))
    out_md = (results_dir / "mp_test.md").read_text(encoding="utf-8")
    assert out_json["simulated"] is False
    assert out_json["model_revision"] == "rev-1"
    assert out_json["hindi_paired"]["status"] == "not_run"
    assert any(c["reader"] == "docling" and c["status"] == "not_run" for c in out_json["configs"])
    assert (results_dir / "mp_test_failures.md").exists()
    assert "## Configuration Matrix" in out_md

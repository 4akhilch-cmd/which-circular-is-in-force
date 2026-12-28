"""Tests for AG-07: real MMLongBench-Doc format, page-budgeted selection, truncation, and Kaggle runner."""

from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from inforce.answer.base import Answerer
from inforce.benchmarks.common import split_dev_test_by_document, write_manifest
from inforce.benchmarks.failure_analysis import format_failure_report_markdown
from inforce.benchmarks.mmlongbench import (
    discover_mmlongbench_pages,
    load_mmlongbench_from_json,
    match_pdf_by_name,
    parse_mmlongbench_row,
    select_smoke_subset,
    select_stratified_docs_under_page_budget,
)
from inforce.benchmarks.report import format_benchmark_markdown
from inforce.benchmarks.runner import (
    build_benchmark_readers,
    record_patram_answers_for_benchmark,
    run_read_phase,
)
from inforce.benchmarks.score_phase import run_score_phase
from inforce.models import AnswerResult, Citation, PageText
from inforce.readers.base import PageImageInput, Reader
from inforce.readers.cached import CacheStore
from inforce.readers.patram import PatramReader, compute_generation_stats, resolve_patram_dtype

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_kaggle_script():
    script_path = REPO_ROOT / "scripts" / "kaggle_mmlongbench.py"
    spec = importlib.util.spec_from_file_location("kaggle_mmlongbench_mod", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _real_format_rows() -> list[dict[str, str]]:
    """Invented fixture matching the exact STRING columns of yubo2333/MMLongBench-Doc."""
    return [
        # Short Research report (2 pages, 3 questions)
        {
            "doc_id": "Report_[2024]_Short.pdf",
            "doc_type": "Research report",
            "question": "What was the Q1 operating margin?",
            "answer": "18.5%",
            "evidence_pages": "[1]",
            "evidence_sources": "['Chart']",
            "answer_format": "Str",
        },
        {
            "doc_id": "Report_[2024]_Short.pdf",
            "doc_type": "Research report",
            "question": "Which two regions exceeded target?",
            "answer": "APAC and EMEA",
            "evidence_pages": "[1, 2]",
            "evidence_sources": "['Table', 'Pure-text']",
            "answer_format": "List",
        },
        {
            "doc_id": "Report_[2024]_Short.pdf",
            "doc_type": "Research report",
            "question": "What is the founder's home phone number?",
            "answer": "Not answerable",
            "evidence_pages": "[]",
            "evidence_sources": "[]",
            "answer_format": "None",
        },
        # Long Research report (15 pages)
        {
            "doc_id": "Report_Long_2024.pdf",
            "doc_type": "Research report",
            "question": "What was the 10-year CAGR?",
            "answer": "6.2%",
            "evidence_pages": "[12, 14]",
            "evidence_sources": "['Chart']",
            "answer_format": "Str",
        },
        # Short Guidebook (3 pages, 3 questions)
        {
            "doc_id": "Guide_Compact.pdf",
            "doc_type": "Guidebook",
            "question": "What is the default backup port?",
            "answer": "8443",
            "evidence_pages": "[1]",
            "evidence_sources": "['Table']",
            "answer_format": "Int",
        },
        {
            "doc_id": "Guide_Compact.pdf",
            "doc_type": "Guidebook",
            "question": "How often are keys rotated?",
            "answer": "90 days",
            "evidence_pages": "[2]",
            "evidence_sources": "['Pure-text']",
            "answer_format": "Str",
        },
        {
            "doc_id": "Guide_Compact.pdf",
            "doc_type": "Guidebook",
            "question": "Which color theme is default?",
            "answer": "Not answerable",
            "evidence_pages": "[]",
            "evidence_sources": "[]",
            "answer_format": "None",
        },
        # Short Brochure (2 pages)
        {
            "doc_id": "Brochure_Mini.pdf",
            "doc_type": "Brochure",
            "question": "What is the warranty duration?",
            "answer": "36 months",
            "evidence_pages": "[2]",
            "evidence_sources": "['Layout']",
            "answer_format": "Str",
        },
    ]


def _write_minimal_pdf(path: Path, num_pages: int = 4) -> Path:
    """Create a tiny valid multi-page PDF 1.4 without external dependencies."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages
    page_ids = [3 + i for i in range(num_pages)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode("ascii"))
    for _ in range(num_pages):
        objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>")

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = sum(len(c) for c in chunks)
    chunks.append(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    chunks.append(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        chunks.append(f"{off:010d} 00000 n \n".encode("ascii"))
    chunks.append(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(b"".join(chunks))
    return path


class _RecordingReader(Reader):
    def __init__(
        self,
        name: str,
        texts: dict[str, str],
        call_log: list[tuple[str, str]],
        truncate_pages: set[str] | None = None,
    ) -> None:
        self.name = name
        self.mode = "markdown" if "markdown" in name or name == "docling" else "ocr"
        self.prompt = "Parse this document to Markdown." if "patram" in name else ""
        self._texts = texts
        self._call_log = call_log
        self._truncate_pages = truncate_pages or set()

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        pid = str(kwargs["page_id"])
        self._call_log.append((self.name, pid))
        truncated = pid in self._truncate_pages
        return PageText(
            page_id=pid,
            text=self._texts.get(pid, "Sample page text."),
            reader_name=self.name,
            mode=self.mode,
            metadata={
                "torch_dtype": "float16",
                "max_new_tokens": 1536,
                "generated_tokens": 1536 if truncated else 120,
                "truncated": truncated,
            },
        )


class _StubPatramAnswerer(Answerer):
    name = "patram_vlm"

    def __init__(self, answers_by_q: dict[str, str]) -> None:
        self._answers = answers_by_q
        self.calls = 0
        self.last_generation_meta: dict[str, Any] = {}

    def answer(self, question: str, hits, chain, as_of=None, pages_by_circular=None, page_quality=None) -> AnswerResult:
        self.calls += 1
        self.last_generation_meta = {
            "torch_dtype": "float16",
            "max_new_tokens": 128,
            "generated_tokens": 12,
            "truncated": False,
        }
        if not hits:
            return AnswerResult(answer="not found", is_not_found=True)
        ans = self._answers.get(question, "not found")
        is_nf = ans.lower() == "not found"
        top = hits[0]
        cit = Citation(top.chunk.circular_no, top.chunk.page_num, top.chunk.page_id, top.chunk.image_path)
        return AnswerResult(answer=ans, citations=() if is_nf else (cit,), is_not_found=is_nf)


def test_real_mmlongbench_column_format_and_page_discovery(tmp_path: Path) -> None:
    rows = _real_format_rows()
    fixture = tmp_path / "mmlongbench_real_fmt.json"
    fixture.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    examples = load_mmlongbench_from_json(fixture)
    assert len(examples) == len(rows)

    ex0 = examples[0]
    assert ex0.doc_id == "Report_[2024]_Short.pdf"
    assert ex0.doc_type == "Research report"
    assert ex0.answers == ("18.5%",)
    assert ex0.evidence_pages == (1,)
    assert ex0.evidence_sources == ("Chart",)
    assert ex0.answer_format == "Str"
    assert ex0.is_unanswerable is False
    assert ex0.example_id == "Report_[2024]_Short.pdf::q0000"

    ex1 = examples[1]
    assert ex1.evidence_pages == (1, 2)
    assert ex1.evidence_sources == ("Table", "Pure-text")

    ex2 = examples[2]
    assert ex2.is_unanswerable is True
    assert ex2.evidence_pages == ()
    assert ex2.evidence_sources == ()

    # Bracket characters in doc_id stem + natural numeric page order (>9 pages)
    pages_dir = tmp_path / "pages"
    pages_dir.mkdir()
    for pnum in (1, 2, 10):
        Image.new("RGB", (32, 32), color=(255, 255, 255)).save(
            pages_dir / f"Report_[2024]_Short_p{pnum}.png"
        )
    discovered = discover_mmlongbench_pages([ex0], pages_dir)
    assert [p.page_num for p in discovered] == [1, 2, 10]
    assert discovered[0].page_id == "Report_[2024]_Short_p1"

    # Dynamic PDF filename matching without hardcoded repo paths
    repo_pdfs = {
        "Report_[2024]_Short.pdf": ("documents/subdir/Report_[2024]_Short.pdf", 120_000),
        "Guide_Compact.pdf": ("documents/Guide_Compact.pdf", 85_000),
    }
    matched = match_pdf_by_name("Report_[2024]_Short.pdf", repo_pdfs)
    assert matched is not None and matched[1][0] == "documents/subdir/Report_[2024]_Short.pdf"
    matched_ci = match_pdf_by_name("guide_compact", repo_pdfs)
    assert matched_ci is not None and matched_ci[0] == "Guide_Compact.pdf"


def test_stratified_page_budget_selection_prefers_shorter_docs() -> None:
    examples = [parse_mmlongbench_row(r, i) for i, r in enumerate(_real_format_rows())]
    page_counts = {
        "Report_[2024]_Short.pdf": 2,
        "Report_Long_2024.pdf": 15,
        "Guide_Compact.pdf": 3,
        "Brochure_Mini.pdf": 2,
    }
    sel_a = select_stratified_docs_under_page_budget(examples, page_counts.get, max_pages=7, seed=42)
    sel_b = select_stratified_docs_under_page_budget(examples, page_counts.get, max_pages=7, seed=42)
    assert sel_a["selected_doc_ids"] == sel_b["selected_doc_ids"]
    assert sel_a["total_pages"] == 7
    assert set(sel_a["selected_doc_ids"]) == {
        "Report_[2024]_Short.pdf",
        "Guide_Compact.pdf",
        "Brochure_Mini.pdf",
    }
    assert "Report_Long_2024.pdf" not in sel_a["selected_doc_ids"]
    assert set(sel_a["doc_type_counts"].keys()) == {"Research report", "Guidebook", "Brochure"}
    assert "Disclosed bias" in sel_a["selection_rule"]

    smoke = select_smoke_subset(examples, page_counts.get, max_pages=3, max_questions=3, seed=42)
    assert smoke["num_docs"] == 1
    assert smoke["total_pages"] <= 3
    assert smoke["num_examples"] <= 3


def test_patram_dtype_resolution_and_truncation_stats() -> None:
    fake_torch = SimpleNamespace(float16="fp16", bfloat16="bf16", float32="fp32")
    assert resolve_patram_dtype("float16", fake_torch) == "fp16"
    assert resolve_patram_dtype("auto", fake_torch) == "auto"
    with pytest.raises(ValueError, match="Unsupported torch_dtype"):
        resolve_patram_dtype("int4", fake_torch)

    readers = build_benchmark_readers(
        ["patram_markdown"], model_id="fake/model", torch_dtype="float16", max_new_tokens=1536
    )
    assert isinstance(readers[0], PatramReader)
    assert readers[0].torch_dtype == "float16"
    assert readers[0].max_new_tokens == 1536

    # Clean EOS termination -> not truncated
    s_clean = compute_generation_stats([[10, 20, 2]], max_new_tokens=3, eos_token_id=2)
    assert s_clean == {"generated_tokens": 3, "max_new_tokens": 3, "truncated": False}
    # Hit max_new_tokens without EOS -> truncated
    s_trunc = compute_generation_stats([[10, 20, 30]], max_new_tokens=3, eos_token_id=2)
    assert s_trunc == {"generated_tokens": 3, "max_new_tokens": 3, "truncated": True}
    # Under cap -> not truncated
    s_short = compute_generation_stats([[10, 20]], max_new_tokens=1536, eos_token_id=2)
    assert s_short["truncated"] is False


def test_kaggle_pipeline_order_resume_truncations_budget_and_smoke(tmp_path: Path) -> None:
    mod = _load_kaggle_script()
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(_real_format_rows(), indent=2), encoding="utf-8")

    pages_dir = tmp_path / "pre_pages"
    pages_dir.mkdir()
    page_texts: dict[str, str] = {}
    doc_specs = [
        ("Report_[2024]_Short.pdf", 2, {
            1: "Q1 operating margin was 18.5%. APAC region exceeded target.",
            2: "EMEA region also exceeded target in Q1.",
        }),
        ("Guide_Compact.pdf", 3, {
            1: "Default backup port is 8443.",
            2: "Keys are rotated every 90 days.",
            3: "Troubleshooting appendix.",
        }),
        ("Brochure_Mini.pdf", 2, {
            1: "Product overview.",
            2: "Warranty duration is 36 months.",
        }),
    ]
    for doc_id, n_pages, texts_map in doc_specs:
        stem = Path(doc_id).stem
        for pn in range(1, n_pages + 1):
            pid = f"{stem}_p{pn:04d}"
            Image.new("RGB", (64, 64), color=(255, 255, 255)).save(pages_dir / f"{pid}.png")
            page_texts[pid] = texts_map[pn]

    # 1. Full run: patram_markdown finishes ALL pages before tesseract/docling start
    work_dir = tmp_path / "work"
    call_log: list[tuple[str, str]] = []
    trunc_page = "Guide_Compact_p0003"
    readers = {
        "patram_markdown": _RecordingReader("patram_markdown", page_texts, call_log, truncate_pages={trunc_page}),
        "tesseract": _RecordingReader("tesseract", page_texts, call_log),
        "docling": _RecordingReader("docling", page_texts, call_log),
    }
    answerer = _StubPatramAnswerer({
        "What was the Q1 operating margin?": "18.5%",
        "Which two regions exceeded target?": "APAC and EMEA",
        "What is the founder's home phone number?": "not found",
        "What is the default backup port?": "8443",
        "How often are keys rotated?": "90 days",
        "Which color theme is default?": "not found",
        "What is the warranty duration?": "36 months",
    })
    args = mod.parse_args([
        "--work-dir", str(work_dir),
        "--data-path", str(fixture),
        "--pages-dir", str(pages_dir),
        "--max-pages", "7",
        "--max-hours", "11",
        "--dtype", "float16",
        "--max-new-tokens", "1536",
        "--bootstrap-resamples", "50",
    ])
    summary = mod.run_pipeline(args, readers_override=readers, answerer_override=answerer)
    assert summary["stopped_early"] is False
    assert summary["selection"]["total_pages"] == 7
    assert summary["truncation_count"] == 1
    assert summary["runtime"]["torch_dtype"] == "float16"
    assert summary["runtime"]["max_new_tokens"] == 1536

    # Verify strict phase order: all 7 patram_markdown calls happen before any tesseract/docling call
    md_indices = [i for i, (r, _) in enumerate(call_log) if r == "patram_markdown"]
    other_indices = [i for i, (r, _) in enumerate(call_log) if r != "patram_markdown"]
    assert len(md_indices) == 7
    assert max(md_indices) < min(other_indices)

    # Verify both per_doc and pooled scored in extractive and patram_vlm results
    ext_json = json.loads(Path(summary["result_files"]["extractive_baseline"]["json"]).read_text(encoding="utf-8"))
    vlm_json = json.loads(Path(summary["result_files"]["patram_vlm"]["json"]).read_text(encoding="utf-8"))
    assert {c["scope"] for c in ext_json["configs"]} == {"per_doc", "pooled"}
    assert {c["scope"] for c in vlm_json["configs"]} == {"per_doc", "pooled"}
    assert all(c["status"] == "ok" for c in vlm_json["configs"])
    assert len(ext_json["truncations"]) == 1
    ext_md = Path(summary["result_files"]["extractive_baseline"]["md"]).read_text(encoding="utf-8")
    assert "Disclosed bias" in ext_md and "float16" in ext_md and "Truncated outputs" in ext_md

    # 2. Resume from a previous cache directory skips all already-read pages and answers
    work_dir_2 = tmp_path / "work_resumed"
    call_log_2: list[tuple[str, str]] = []
    readers_2 = {
        "patram_markdown": _RecordingReader("patram_markdown", page_texts, call_log_2),
        "tesseract": _RecordingReader("tesseract", page_texts, call_log_2),
        "docling": _RecordingReader("docling", page_texts, call_log_2),
    }
    answerer_2 = _StubPatramAnswerer({})
    args_2 = mod.parse_args([
        "--work-dir", str(work_dir_2),
        "--resume-from", str(work_dir),
        "--data-path", str(fixture),
        "--pages-dir", str(pages_dir),
        "--max-pages", "7",
        "--bootstrap-resamples", "50",
    ])
    summary_2 = mod.run_pipeline(args_2, readers_override=readers_2, answerer_override=answerer_2)
    assert call_log_2 == []
    assert answerer_2.calls == 0
    assert summary_2["read_stats"]["patram_markdown"]["skipped"] == 7

    # 3. Clean stop when --max-hours 0 is reached
    work_dir_budget = tmp_path / "work_budget"
    call_log_3: list[tuple[str, str]] = []
    readers_3 = {
        "patram_markdown": _RecordingReader("patram_markdown", page_texts, call_log_3),
        "tesseract": _RecordingReader("tesseract", page_texts, call_log_3),
        "docling": _RecordingReader("docling", page_texts, call_log_3),
    }
    args_budget = mod.parse_args([
        "--work-dir", str(work_dir_budget),
        "--data-path", str(fixture),
        "--pages-dir", str(pages_dir),
        "--max-pages", "7",
        "--max-hours", "0",
        "--bootstrap-resamples", "20",
    ])
    summary_budget = mod.run_pipeline(args_budget, readers_override=readers_3, answerer_override=answerer_2)
    assert summary_budget["stopped_early"] is True
    assert call_log_3 == []
    assert (work_dir_budget / "run_state.json").exists()

    # 4. Mid-run cut-off (save after every page) and clean resume from page 3 onward
    work_dir_cut = tmp_path / "work_cut"
    cut_log: list[tuple[str, str]] = []

    class _CutAfterTwoReader(_RecordingReader):
        def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
            if len(self._call_log) >= 2:
                raise KeyboardInterrupt("Simulated Kaggle session cutoff")
            return super().read(page_image, **kwargs)

    cut_readers = {
        "patram_markdown": _CutAfterTwoReader("patram_markdown", page_texts, cut_log),
        "tesseract": _RecordingReader("tesseract", page_texts, cut_log),
        "docling": _RecordingReader("docling", page_texts, cut_log),
    }
    args_cut = mod.parse_args([
        "--work-dir", str(work_dir_cut),
        "--data-path", str(fixture),
        "--pages-dir", str(pages_dir),
        "--max-pages", "7",
        "--bootstrap-resamples", "20",
    ])
    with pytest.raises(KeyboardInterrupt):
        mod.run_pipeline(args_cut, readers_override=cut_readers, answerer_override=answerer)
    partial_store = CacheStore.load(work_dir_cut / "mmlongbench_cache.json")
    assert len(partial_store.records.get("patram_markdown", {})) == 2

    resume_log: list[tuple[str, str]] = []
    resume_readers = {
        "patram_markdown": _RecordingReader("patram_markdown", page_texts, resume_log),
        "tesseract": _RecordingReader("tesseract", page_texts, resume_log),
        "docling": _RecordingReader("docling", page_texts, resume_log),
    }
    summary_resumed = mod.run_pipeline(args_cut, readers_override=resume_readers, answerer_override=answerer)
    assert summary_resumed["read_stats"]["patram_markdown"]["skipped"] == 2
    assert summary_resumed["read_stats"]["patram_markdown"]["recorded"] == 5

    # 5. --smoke end-to-end: 1 short doc, <=3 pages, <=3 questions
    work_dir_smoke = tmp_path / "work_smoke"
    call_log_smoke: list[tuple[str, str]] = []
    readers_smoke = {
        "patram_markdown": _RecordingReader("patram_markdown", page_texts, call_log_smoke),
        "tesseract": _RecordingReader("tesseract", page_texts, call_log_smoke),
        "docling": _RecordingReader("docling", page_texts, call_log_smoke),
    }
    args_smoke = mod.parse_args([
        "--work-dir", str(work_dir_smoke),
        "--data-path", str(fixture),
        "--pages-dir", str(pages_dir),
        "--smoke",
        "--bootstrap-resamples", "20",
    ])
    summary_smoke = mod.run_pipeline(args_smoke, readers_override=readers_smoke, answerer_override=answerer)
    assert summary_smoke["smoke"] is True
    assert summary_smoke["selection"]["num_docs"] == 1
    assert summary_smoke["selection"]["total_pages"] <= 3
    assert summary_smoke["selection"]["num_examples"] <= 3
    assert Path(summary_smoke["result_files"]["patram_vlm"]["md"]).exists()


@pytest.mark.skipif(
    importlib.util.find_spec("pypdfium2") is None,
    reason="pypdfium2 not installed in this environment",
)
def test_tiny_generated_pdf_smoke_with_pypdfium2(tmp_path: Path) -> None:
    mod = _load_kaggle_script()
    pdfs_dir = tmp_path / "pdfs"
    pdfs_dir.mkdir()
    pdf_path = _write_minimal_pdf(pdfs_dir / "Guide_Compact.pdf", num_pages=4)
    assert mod.get_pdf_page_count(pdf_path) == 4

    rows = [r for r in _real_format_rows() if r["doc_id"] == "Guide_Compact.pdf"]
    fixture = tmp_path / "pdf_fixture.json"
    fixture.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    call_log: list[tuple[str, str]] = []
    texts = {
        "Guide_Compact_p0001": "Default backup port is 8443.",
        "Guide_Compact_p0002": "Keys are rotated every 90 days.",
        "Guide_Compact_p0003": "Appendix.",
    }
    readers = {
        "patram_markdown": _RecordingReader("patram_markdown", texts, call_log),
        "tesseract": _RecordingReader("tesseract", texts, call_log),
        "docling": _RecordingReader("docling", texts, call_log),
    }
    answerer = _StubPatramAnswerer({
        "What is the default backup port?": "8443",
        "How often are keys rotated?": "90 days",
        "Which color theme is default?": "not found",
    })
    work_dir = tmp_path / "pdf_smoke_work"
    args = mod.parse_args([
        "--work-dir", str(work_dir),
        "--data-path", str(fixture),
        "--pdfs-dir", str(pdfs_dir),
        "--smoke",
        "--bootstrap-resamples", "20",
    ])
    summary = mod.run_pipeline(args, readers_override=readers, answerer_override=answerer)
    assert summary["selection"]["total_pages"] == 3
    rendered_pngs = sorted((work_dir / "pages").glob("Guide_Compact_p*.png"))
    assert len(rendered_pngs) == 3


def test_benchmark_signatures_match() -> None:
    # Verify exact parameter names on benchmark functions called by scripts/kaggle_mmlongbench.py
    assert {"names", "model_id", "tesseract_lang", "torch_dtype", "max_new_tokens", "device_map"} <= set(
        inspect.signature(build_benchmark_readers).parameters
    )
    assert {
        "readers", "pages", "cache_path", "benchmark", "seed", "model_id",
        "model_revision", "config", "overwrite", "deadline_monotonic", "progress_callback",
    } <= set(inspect.signature(run_read_phase).parameters)
    assert {
        "answerer", "store", "cache_path", "examples", "pages", "reader_name",
        "chunker_name", "scope", "top_k", "overwrite", "deadline_monotonic",
    } <= set(inspect.signature(record_patram_answers_for_benchmark).parameters)
    assert {
        "store", "examples", "pages", "benchmark", "split", "readers", "chunkers",
        "scopes", "dense_modes", "dense_model", "dense_encoder", "answerer_name",
        "top_k", "n_resamples", "seed", "compare_pairs", "hindi_questions", "license_note",
    } <= set(inspect.signature(run_score_phase).parameters)
    assert {"examples", "dev_ratio", "seed"} <= set(inspect.signature(split_dev_test_by_document).parameters)
    assert {"path", "benchmark", "seed", "dev_examples", "test_examples", "extra"} <= set(
        inspect.signature(write_manifest).parameters
    )
    assert {"payload", "failure_report"} <= set(inspect.signature(format_benchmark_markdown).parameters)
    assert {"report", "max_rows"} <= set(inspect.signature(format_failure_report_markdown).parameters)


def test_kaggle_notebook_valid() -> None:
    nb_path = REPO_ROOT / "probe" / "kaggle" / "patram_bench.ipynb"
    if not nb_path.exists():
        pytest.skip("probe/kaggle/patram_bench.ipynb is excluded from clean public copy.")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    all_src = "\n".join(
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
    )
    assert "UserSecretsClient().get_secret(\"HF_TOKEN\")" in all_src
    assert "kaggle_mmlongbench.py" in all_src
    assert "--smoke" in all_src
    assert "--dtype" in all_src and "float16" in all_src
    assert "--max-pages" in all_src and "600" in all_src
    assert "--max-hours" in all_src and "11.0" in all_src
    assert "pypdfium2==" in all_src and "transformers==" in all_src

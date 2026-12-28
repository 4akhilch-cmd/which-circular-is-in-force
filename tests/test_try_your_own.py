"""Unit tests for inforce.try_your_own using a fake reader (CPU only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.models import PageText
from inforce.readers.base import PageImageInput, Reader, resolve_page_id
from inforce.try_your_own import (
    DEFAULT_MAX_PAGES,
    ask_folder,
    build_kaggle_patram_pair,
    estimate_read_time,
    prepare_folder,
)


class _FakeReader(Reader):
    name = "fake_patram_markdown"

    def __init__(self, texts_by_stem: dict[str, str]) -> None:
        self.texts_by_stem = texts_by_stem
        self.read_calls: list[str] = []

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        pid = resolve_page_id(page_image, kwargs.get("page_id"))
        self.read_calls.append(pid)
        stem = Path(str(page_image)).stem
        text = self.texts_by_stem.get(stem, f"Plain page text for {stem}.")
        return PageText(page_id=pid, text=text, reader_name=self.name, mode="markdown")


def _make_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 160), color=(255, 255, 255)).save(path, format="PNG")
    return path


def test_prepare_folder_caps_pages_and_estimates_time(tmp_path: Path, capsys: Any) -> None:
    docs_dir = tmp_path / "docs"
    for i in range(1, 6):
        _make_png(docs_dir / f"memo_p{i}.png")

    reader = _FakeReader({})
    summary = prepare_folder(
        folder=docs_dir,
        reader=reader,
        index_path=tmp_path / "idx.json",
        max_pages=3,
        seconds_per_page=10.0,
    )

    assert DEFAULT_MAX_PAGES == 30
    assert summary["total_discovered_pages"] == 5
    assert summary["num_pages"] == 3
    assert summary["capped"] is True
    assert len(reader.read_calls) == 3
    assert summary["time_estimate"]["estimated_seconds"] == 30.0
    out = capsys.readouterr().out
    assert "reading 3 of them" in out
    assert "Estimated Patram 1.5 read time" in out


def test_plain_documents_without_supersession_still_answer_and_say_so(tmp_path: Path) -> None:
    docs_dir = tmp_path / "plain_docs"
    p1 = _make_png(docs_dir / "handbook_p1.png")
    _make_png(docs_dir / "handbook_p2.png")

    reader = _FakeReader(
        {
            "handbook_p1": (
                "# Employee Travel Policy\n"
                "Domestic Meal Allowance: INR 1,800 per day.\n"
                "Receipts must be submitted within 15 days."
            ),
            "handbook_p2": (
                "# Employee Travel Policy (Continued)\n"
                "Hotel Reimbursement Cap: INR 6,500 per night."
            ),
        }
    )
    idx_path = tmp_path / "plain_index.json"
    summary = prepare_folder(docs_dir, reader=reader, index_path=idx_path, max_pages=30)

    assert summary["has_supersession_links"] is False
    assert summary["retrieval_mode"] == "plain_retrieval"
    assert "plain retrieval" in summary["mode_note"].lower()

    ans = ask_folder(
        question="What is the domestic meal allowance?",
        index_path=idx_path,
        answerer=ExtractiveBaselineAnswerer(),
    )
    assert "1,800" in ans["answer"]
    assert ans["cited_document"] is not None
    assert ans["cited_page"] == 1
    assert Path(ans["cited_image"]).resolve() == p1.resolve()
    assert ans["retrieval_mode"] == "plain_retrieval"
    assert "plain retrieval" in ans["mode_note"].lower()


def test_documents_with_supersession_filter_stale_circular(tmp_path: Path) -> None:
    docs_dir = tmp_path / "circs"
    _make_png(docs_dir / "old_p1.png")
    new_png = _make_png(docs_dir / "new_p1.png")

    reader = _FakeReader(
        {
            "old_p1": (
                "Circular No.: DEMO/2022/CIR/001\n"
                "Effective Date: 2022-01-10\n"
                "Subject: Cash Withdrawal Limit\n"
                "Daily ATM Cash Withdrawal Limit: INR 25,000."
            ),
            "new_p1": (
                "Circular No.: DEMO/2025/CIR/002\n"
                "Effective Date: 2025-03-01\n"
                "Subject: Cash Withdrawal Limit\n"
                "Issued in supersession of DEMO/2022/CIR/001 dated 2022-01-10.\n"
                "Daily ATM Cash Withdrawal Limit: INR 50,000."
            ),
        }
    )
    idx_path = tmp_path / "circ_index.json"
    summary = prepare_folder(docs_dir, reader=reader, index_path=idx_path, max_pages=30)

    assert summary["has_supersession_links"] is True
    assert summary["retrieval_mode"] == "inforce"

    ans = ask_folder(
        question="What is the daily ATM cash withdrawal limit?",
        index_path=idx_path,
        answerer=ExtractiveBaselineAnswerer(),
    )
    assert "50,000" in ans["answer"]
    assert ans["cited_document"] == "DEMO/2025/CIR/002"
    assert ans["cited_page"] == 1
    assert Path(ans["cited_image"]).resolve() == new_png.resolve()
    assert ans["retrieval_mode"] == "inforce"


def test_build_kaggle_patram_pair_shares_single_float16_auto_model() -> None:
    reader, steps = build_kaggle_patram_pair()
    answerer = steps.model
    assert reader.mode == "markdown"
    assert reader.torch_dtype == "float16"
    assert reader.device_map == "auto"
    assert reader.share_model is True
    assert answerer.torch_dtype == "float16"
    assert answerer.device_map == "auto"
    assert answerer.share_model is True
    assert reader.model_id == answerer.model_id
    est = estimate_read_time(12, seconds_per_page=10.0)
    assert est["estimated_minutes"] == 2.0


def test_page_limit_is_shared_between_documents() -> None:
    from inforce.try_your_own import fair_page_counts

    assert fair_page_counts([50, 2, 20], 12) == [5, 2, 5]
    assert fair_page_counts([3, 1], 30) == [3, 1]


def test_notebook_and_package_pin_the_transformers_version_patram_needs():
    """Newer transformers versions cannot load Patram 1.5 (seen on Kaggle, 28 Dec 2026)."""
    root = Path(__file__).resolve().parents[1]
    notebook = next(p for p in (root / "notebooks/try_your_own.ipynb", root / "probe/kaggle/try_your_own.ipynb") if p.is_file())
    assert "transformers==4.57.6" in notebook.read_text(encoding="utf-8")
    assert "transformers==4.57.6" in (root / "pyproject.toml").read_text(encoding="utf-8")

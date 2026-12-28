"""Tests for MP-DocVQA defensive loader, stratified subsets, document splits, and Hindi pairing."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from inforce.benchmarks.common import (
    BenchmarkExample,
    load_manifest,
    load_paired_hindi_questions,
    select_stratified_doc_subset,
    split_dev_test_by_document,
    write_manifest,
)
from inforce.benchmarks.mp_docvqa import (
    MP_DOCVQA_LICENSE_NOTE,
    load_mp_docvqa_from_json,
    parse_mp_docvqa_rows,
)


def _png_bytes(color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_mp_docvqa_defensive_schema_lists_found_fields(tmp_path: Path) -> None:
    bad_rows = [{"foo": "bar", "weird_col": 123}]
    with pytest.raises(ValueError) as exc_info:
        parse_mp_docvqa_rows(bad_rows, pages_dir=tmp_path / "pages")
    msg = str(exc_info.value)
    assert "Fields found: ['foo', 'weird_col']" in msg
    assert "question" in msg and "answer" in msg and "page images" in msg


def test_mp_docvqa_parses_hf_numbered_images(tmp_path: Path) -> None:
    assert "lmms-lab/MP-DocVQA" in MP_DOCVQA_LICENSE_NOTE
    hf_rows = [
        {
            "questionId": "q100", "doc_id": "doc_01", "question": "What is the invoice total?",
            "answers": ["$1,250", "1250"], "answer_page_idx": 1, "page_ids": ["doc_01_p01", "doc_01_p02"],
            "image_1": {"bytes": _png_bytes((255, 255, 255))},
            "image_2": Image.new("RGB", (64, 64), color=(230, 230, 230)), "image_3": None,
        },
        {
            "questionId": "q101", "doc_id": "doc_01", "question": "Who signed the invoice?",
            "answers": ["A. Rao"], "answer_page_idx": 0, "page_ids": ["doc_01_p01", "doc_01_p02"],
            "image_1": {"bytes": _png_bytes((255, 255, 255))},
            "image_2": {"bytes": _png_bytes((230, 230, 230))},
        },
    ]
    examples, pages = parse_mp_docvqa_rows(hf_rows, pages_dir=tmp_path / "hf_pages")
    assert len(examples) == 2 and len(pages) == 2
    assert examples[0].evidence_pages == (2,) and examples[1].evidence_pages == (1,)
    assert examples[0].stratum == "2_4_pages"
    assert all(Path(p.image_path).exists() for p in pages)


def test_mp_docvqa_parses_json_list_fixture(tmp_path: Path) -> None:
    img_p = tmp_path / "p1.png"
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(img_p)
    jpath = tmp_path / "mp.json"
    jpath.write_text(json.dumps([{
        "question_id": "q200", "doc_id": "doc_02", "question": "What date?",
        "answers": ["2025-03-01"], "answer_page": 1, "page_images": ["p1.png"],
    }]), encoding="utf-8")
    j_exs, j_pages = load_mp_docvqa_from_json(jpath, pages_dir=tmp_path / "out")
    assert len(j_exs) == 1 and j_exs[0].evidence_pages == (1,)
    assert Path(j_pages[0].image_path).exists()


def test_mp_docvqa_out_of_range_page_raises(tmp_path: Path) -> None:
    rows = [{
        "questionId": "q1", "doc_id": "d1", "question": "Q?",
        "answers": ["A"], "answer_page_idx": 5, "image_1": Image.new("RGB", (32, 32)),
    }]
    with pytest.raises(ValueError, match="out-of-range answer page"):
        parse_mp_docvqa_rows(rows, pages_dir=tmp_path / "p")


def test_stratified_subset_and_dev_test_split_by_document(tmp_path: Path) -> None:
    examples = [
        BenchmarkExample(f"d{d}_q{q}", f"doc_{d}", f"Q{q}?", ("ans",), (1,), stratum=("A" if d < 4 else "B"))
        for d in range(8) for q in range(2)
    ]
    sub1 = select_stratified_doc_subset(examples, limit_docs=4, seed=7)
    sub2 = select_stratified_doc_subset(examples, limit_docs=4, seed=7)
    assert sub1 == sub2
    chosen_docs = {ex.doc_id for ex in sub1}
    assert len(chosen_docs) == 4
    assert len(sub1) == 8  # all 2 questions per chosen doc preserved
    strata = {ex.stratum for ex in sub1}
    assert strata == {"A", "B"}

    dev, test = split_dev_test_by_document(sub1, dev_ratio=0.5, seed=7)
    dev_docs = {ex.doc_id for ex in dev}
    test_docs = {ex.doc_id for ex in test}
    assert dev_docs and test_docs
    assert dev_docs.isdisjoint(test_docs)  # strict split BY DOCUMENT
    assert len(dev) + len(test) == len(sub1)

    mf_path = tmp_path / "manifest.json"
    write_manifest(mf_path, "mp_docvqa", seed=7, dev_examples=dev, test_examples=test)
    loaded = load_manifest(mf_path)
    assert loaded["split_unit"] == "document"
    assert set(loaded["docs"]["dev"]).isdisjoint(set(loaded["docs"]["test"]))


def test_paired_hindi_loader_valid_and_defensive(tmp_path: Path) -> None:
    ok_file = tmp_path / "hi.jsonl"
    ok_file.write_text(
        json.dumps({"example_id": "e1", "question_hi": "कुल राशि क्या है?"}) + "\n"
        + json.dumps({"example_id": "e2", "question_hi": "दिनांक क्या है?"}) + "\n",
        encoding="utf-8",
    )
    paired = load_paired_hindi_questions(ok_file)
    assert paired == {"e1": "कुल राशि क्या है?", "e2": "दिनांक क्या है?"}

    bad_file = tmp_path / "bad_hi.json"
    bad_file.write_text(json.dumps([{"wrong_key": "abc"}]), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Fields found: \['wrong_key'\]"):
        load_paired_hindi_questions(bad_file)

"""Tests for quality gate, OCR circular matching, uncertain chains, and fail-fast loading."""

from __future__ import annotations

import importlib.util
import sys
import types
from datetime import date
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFilter

from inforce.answer.extractive import ExtractiveAnswerer
from inforce.eval.metrics import (
    compute_eval_row,
    is_answer_correct,
    is_answered_wrong,
    is_sent_to_review,
)
from inforce.links.chain import build_chain_from_pages
from inforce.links.fuzzy import match_known_circular
from inforce.models import AnswerResult, Chunk, PageText, Question, RetrievalHit
from inforce.quality import (
    UNREADABLE_ANSWER,
    QualityGateConfig,
    assess_page_quality,
    compute_garbled_token_ratio,
    compute_reader_agreement,
)
from inforce.readers.base import ModelLoadError
from inforce.readers.patram import PatramReader
from inforce.retrieve.chunkers import PageInput


def _make_sharp_page() -> Image.Image:
    img = Image.new("RGB", (900, 1200), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    for y in range(60, 1000, 36):
        draw.rectangle([60, y, 820, y + 8], fill=(15, 15, 15))
    return img


def test_quality_gate_image_text_and_reader_disagreement() -> None:
    cfg = QualityGateConfig()
    clean_text = (
        "Circular No.: REG/2025/CIR/001\n"
        "All regulated entities must maintain a minimum reserve ratio of 18%."
    )
    sharp_img = _make_sharp_page()
    q_ok = assess_page_quality("p_clean", clean_text, image_path=sharp_img, config=cfg)
    assert q_ok.readable is True
    assert q_ok.reasons == ()

    # Low resolution and blurry image must be flagged
    tiny_blur = sharp_img.resize((420, 560)).filter(ImageFilter.GaussianBlur(radius=2.0))
    q_img = assess_page_quality("p_blur", clean_text, image_path=tiny_blur, config=cfg)
    assert q_img.readable is False
    assert "low_resolution" in q_img.reasons
    assert "low_sharpness" in q_img.reasons

    # Garbled OCR tokens must be flagged even on a sharp image
    garbled_text = (
        "Cwrcuter No MFCA202$C R00) Ettectve Date 20280201\n"
        "COmMphance ststAory @iR 40 teat Gwmrdx f1x$ b3r# z9q!"
    )
    assert compute_garbled_token_ratio(garbled_text) > cfg.max_garbled_ratio
    q_txt = assess_page_quality("p_garbled", garbled_text, image_path=sharp_img, config=cfg)
    assert q_txt.readable is False
    assert "garbled_text" in q_txt.reasons

    # Markdown vs plain OCR with same words should agree; conflicting reads should disagree
    md_text = "## Schedule\n| Tier | Cap |\n| --- | --- |\n| Tier 1 | INR 50,000 |"
    plain_text = "Schedule Tier Cap Tier 1 INR 50,000"
    assert compute_reader_agreement(md_text, plain_text) >= 0.95

    conflicting = "Completely different garbled numbers USD 999 invalid text"
    q_dis = assess_page_quality(
        "p_disagree",
        clean_text,
        image_path=sharp_img,
        secondary_text=conflicting,
        config=cfg,
    )
    assert q_dis.readable is False
    assert "reader_disagreement" in q_dis.reasons


def test_quality_gate_answerer_and_eval_wrong_review_metrics() -> None:
    pages_by_doc = {
        "doc_0000": [
            PageText(
                page_id="p_bad",
                reader_name="fake",
                text=(
                    "Circular No.: NOVA/2025/CIR/010\n"
                    "Effective Date: 2025-02-01\n"
                    "Subject: Custodian Liquidity Buffer\n"
                    "Mandatory custodian liquidity buffer floor: 14%."
                ),
            )
        ]
    }
    chain, _ = build_chain_from_pages(pages_by_doc)
    page_inp = PageInput("NOVA/2025/CIR/010", "p_bad", 1, pages_by_doc["doc_0000"][0].text)
    hit = RetrievalHit(Chunk("p_bad::p0", "NOVA/2025/CIR/010", "p_bad", 1, page_inp.text, "page"), 9.0, "current")

    bad_pq = assess_page_quality("p_bad", "x", config=QualityGateConfig())
    ans = ExtractiveAnswerer()
    res_review = ans.answer(
        "What is the custodian liquidity buffer floor?",
        hits=[hit],
        chain=chain,
        pages_by_circular={"NOVA/2025/CIR/010": [page_inp]},
        page_quality={"p_bad": bad_pq},
    )
    assert res_review.is_unreadable is True
    assert res_review.answer == UNREADABLE_ANSWER
    assert is_sent_to_review(res_review) is True
    assert is_answer_correct(
        Question("q1", "What is the custodian liquidity buffer floor?", "current", "14%", "NOVA/2025/CIR/010", 1),
        res_review,
    ) is False
    assert is_answered_wrong(
        Question("q1", "What is the custodian liquidity buffer floor?", "current", "14%", "NOVA/2025/CIR/010", 1),
        res_review,
    ) is False

    q1 = Question("q1", "Buffer?", "current", "14%", "NOVA/2025/CIR/010", 1)
    q2 = Question("q2", "Buffer?", "current", "14%", "NOVA/2025/CIR/010", 1)
    q3 = Question("q3", "Buffer?", "current", "14%", "NOVA/2025/CIR/010", 1)
    res_ok = AnswerResult(answer="14%", source_circular="NOVA/2025/CIR/010", source_status="current")
    res_bad = AnswerResult(answer="99%", source_circular="NOVA/2025/CIR/010", source_status="current")
    row = compute_eval_row(
        "fake", "page", True, 5, [(q1, [hit], res_ok), (q2, [hit], res_bad), (q3, [hit], res_review)], quality_gate=True
    )
    assert row.quality_gate is True
    assert row.answer_acc.successes == 1
    assert row.answered_wrong_rate.successes == 1
    assert row.sent_to_review_rate.successes == 1


def test_circular_matching_single_char_ocr_without_false_links() -> None:
    known = [
        "MFCA/2021/CIR/001",
        "MFCA/2023/CIR/014",
        "MFCA/2024/CIR/025",
    ]
    # Single-character OCR errors must survive
    assert match_known_circular("MFCA/2021/CIR/00l", known) == "MFCA/2021/CIR/001"
    assert match_known_circular("MFCA/2023/CR/014", known) == "MFCA/2023/CIR/014"
    assert match_known_circular("MFGA/2023/CIR/014", known) == "MFCA/2023/CIR/014"
    assert match_known_circular("MFCA2024/CIR/025", known) == "MFCA/2024/CIR/025"
    # A garbled serial digit is never guessed, even with only one close candidate.
    assert match_known_circular("MFCA/2024/CIR/02)", known) is None

    # Genuinely different circulars (different serial or year) MUST NOT link
    assert match_known_circular("MFCA/2021/CIR/002", known) is None
    assert match_known_circular("MFCA/2022/CIR/001", known) is None
    assert match_known_circular("MFCA/2023/CIR/015", known) is None
    assert match_known_circular("MFCA/2024/CIR/026", known) is None

    # Ambiguous OCR symbol across two circulars in the same year must return None
    assert match_known_circular("MFCA/2023/CIR/01)", ["MFCA/2023/CIR/014", "MFCA/2023/CIR/015"]) is None


def test_unresolved_supersession_marks_chain_uncertain_and_states_in_answer() -> None:
    pages_by_doc = {
        "doc_0000": [
            PageText(
                page_id="p1",
                reader_name="fake",
                text=(
                    "Circular No.: REG/2022/CIR/001\n"
                    "Effective Date: 2022-01-10\n"
                    "Subject: Clearinghouse Margin Rules\n"
                    "Clearinghouse initial margin floor: 12%."
                ),
            )
        ],
        "doc_0001": [
            PageText(
                page_id="p2",
                reader_name="fake",
                text=(
                    "Circular No.: REG/2025/CIR/009\n"
                    "Effective Date: 2025-03-01\n"
                    "Subject: Clearinghouse Margin Rules\n"
                    "Issued in supersession of REG/2023/CIR/005 dated 2023-06-01.\n"
                    "Clearinghouse initial margin floor: 16%."
                ),
            )
        ],
        "doc_0002": [
            PageText(
                page_id="p3",
                reader_name="fake",
                text=(
                    "Circular No.: REG/2025/CIR/020\n"
                    "Effective Date: 2025-04-01\n"
                    "Subject: Unrelated Vault Audit Norms\n"
                    "Vault audit frequency: 6 months."
                ),
            )
        ],
    }
    chain, _ = build_chain_from_pages(pages_by_doc)

    # REG/2023/CIR/005 is missing -> must NOT falsely link to 001, and must mark chain uncertain
    assert chain.is_chain_uncertain("REG/2025/CIR/009") is True
    assert chain.is_chain_uncertain("REG/2022/CIR/001") is True  # same subject with broken supersession
    assert chain.is_chain_uncertain("REG/2025/CIR/020") is False  # unrelated topic remains certain
    assert len(chain.unresolved_references("REG/2025/CIR/009")) == 1

    page2 = PageInput("REG/2025/CIR/009", "p2", 1, pages_by_doc["doc_0001"][0].text)
    hit = RetrievalHit(Chunk("p2::p0", "REG/2025/CIR/009", "p2", 1, page2.text, "page"), 9.5, "current")
    res = ExtractiveAnswerer().answer(
        "What is the clearinghouse initial margin floor?",
        hits=[hit],
        chain=chain,
        pages_by_circular={"REG/2025/CIR/009": [page2]},
    )
    assert res.chain_uncertain is True
    assert "16%" in res.answer
    assert "uncertain" in res.answer.lower()
    assert "REG/2023/CIR/005" in res.answer


def test_patram_reader_and_record_gpu_stop_immediately_on_model_load_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    PatramReader.release_shared_models()
    load_calls = 0

    fake_torch = types.ModuleType("torch")
    fake_tf = types.ModuleType("transformers")

    class _BoomProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            nonlocal load_calls
            load_calls += 1
            raise OSError("corrupted model weights")

    class _DummyModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise AssertionError("should not reach model load")

    fake_tf.AutoProcessor = _BoomProcessor  # type: ignore[attr-defined]
    fake_tf.AutoModelForImageTextToText = _DummyModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    r_ocr = PatramReader(mode="ocr", model_id="fake/broken-model", share_model=True)
    r_md = PatramReader(mode="markdown", model_id="fake/broken-model", share_model=True)

    # Multiple read attempts across shared readers only attempt from_pretrained ONCE
    with pytest.raises(ModelLoadError):
        r_ocr.load()
    with pytest.raises(ModelLoadError):
        r_ocr.load()
    with pytest.raises(ModelLoadError):
        r_md.load()
    assert load_calls == 1

    # Verify record_gpu.record_pages stops immediately on ModelLoadError (not once per page)
    PatramReader.release_shared_models()
    load_calls = 0
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "record_gpu.py"
    spec = importlib.util.spec_from_file_location("record_gpu_failfast", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    pages = [
        {"page_id": f"doc_{i}_p1", "image_path": f"p{i}.png", "page_num": 1}
        for i in range(5)
    ]
    r_bad = PatramReader(mode="ocr", model_id="fake/broken-model", share_model=True)
    with pytest.raises(ModelLoadError):
        mod.record_pages([r_bad], pages, tmp_path, tmp_path / "out.json")
    assert load_calls == 1
    PatramReader.release_shared_models()

"""Tests for evaluation metrics, Wilson CIs, and ExtractiveAnswerer."""

from __future__ import annotations

from datetime import date

import pytest

from inforce.answer.base import extract_as_of_date
from inforce.answer.extractive import ExtractiveAnswerer
from inforce.eval.metrics import (
    compute_eval_row,
    is_answer_correct,
    is_citation_correct,
    is_recall_hit,
    is_stale_answer,
    normalize_value,
    wilson_ci,
)
from inforce.links.chain import SupersessionChain
from inforce.models import (
    AnswerResult,
    Chunk,
    CircularMeta,
    Citation,
    Question,
    RetrievalHit,
    SupersessionLink,
)
from inforce.retrieve.chunkers import PageInput


def test_wilson_ci_bounds_and_edge_cases() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)

    rate, lo, hi = wilson_ci(50, 100)
    assert rate == pytest.approx(0.5)
    assert 0.39 < lo < 0.42
    assert 0.58 < hi < 0.61

    r0, lo0, hi0 = wilson_ci(0, 20)
    assert r0 == 0.0 and lo0 == 0.0 and hi0 > 0.0

    r1, lo1, hi1 = wilson_ci(20, 20)
    assert r1 == 1.0 and lo1 < 1.0 and hi1 == 1.0


def test_metric_helpers_and_eval_row() -> None:
    assert normalize_value(" INR  75,000 ") == "inr 75000"

    q_cur = Question(
        question_id="q1",
        question="What is the wallet limit?",
        qtype="current",
        gold_answer="INR 75,000",
        gold_circular="REG/2025/CIR/002",
        gold_page=1,
        stale_values=("INR 20,000",),
    )
    q_chg = Question(
        question_id="q2",
        question="What changed for the wallet limit?",
        qtype="what_changed",
        gold_answer="INR 75,000",
        gold_circular="REG/2025/CIR/002",
        gold_page=1,
        gold_replaced_value="INR 20,000",
        stale_values=("INR 20,000",),
    )
    q_nf = Question(
        question_id="q3",
        question="What is the crypto staking requirement?",
        qtype="not_found",
        gold_answer="not found",
        gold_circular=None,
        gold_page=None,
    )

    hit_good = RetrievalHit(
        chunk=Chunk("p2::p0", "REG/2025/CIR/002", "p2", 1, "Limit: INR 75,000", "page"),
        score=8.0,
        status="current",
    )
    hit_stale = RetrievalHit(
        chunk=Chunk("p1::p0", "REG/2021/CIR/001", "p1", 1, "Limit: INR 20,000", "page"),
        score=7.5,
        status="superseded",
    )

    res_good = AnswerResult(
        answer="INR 75,000",
        citations=(Citation("REG/2025/CIR/002", 1),),
        replaced_value="INR 20,000",
        source_circular="REG/2025/CIR/002",
        source_status="current",
    )
    res_stale = AnswerResult(
        answer="INR 20,000",
        citations=(Citation("REG/2021/CIR/001", 1),),
        source_circular="REG/2021/CIR/001",
        source_status="superseded",
    )
    res_nf = AnswerResult(answer="not found", is_not_found=True)

    assert is_answer_correct(q_cur, res_good) is True
    assert is_stale_answer(q_cur, res_good) is False
    assert is_stale_answer(q_cur, res_stale) is True
    assert is_citation_correct(q_cur, res_good) is True
    assert is_recall_hit(q_cur, [hit_good]) is True

    # what_changed requires both current and replaced value
    res_chg_missing_old = AnswerResult(
        answer="INR 75,000",
        citations=(Citation("REG/2025/CIR/002", 1),),
        replaced_value=None,
    )
    assert is_answer_correct(q_chg, res_chg_missing_old) is False
    assert is_answer_correct(q_chg, res_good) is True

    assert is_answer_correct(q_nf, res_nf) is True
    assert is_citation_correct(q_nf, res_nf) is True

    row = compute_eval_row(
        reader="fake",
        chunker="page",
        status_filter=True,
        top_k=5,
        records=[
            (q_cur, [hit_good], res_good),
            (q_chg, [hit_stale], res_stale),
            (q_nf, [], res_nf),
        ],
    )
    assert row.answer_acc.successes == 2 and row.answer_acc.total == 3
    assert row.stale_rate.successes == 1 and row.stale_rate.total == 2
    assert row.recall_at_k.successes == 1 and row.recall_at_k.total == 2
    assert row.not_found_acc.successes == 1 and row.not_found_acc.total == 1


def test_extract_as_of_date() -> None:
    assert extract_as_of_date("As of 2022-01-21, what is the wallet limit?") == date(2022, 1, 21)
    assert extract_as_of_date("Effective on 15 May 2023, what is the cap?") == date(2023, 5, 15)
    assert extract_as_of_date("What is the current wallet limit?") is None


def test_extractive_answerer_prose_table_replaced_and_abstention() -> None:
    c1 = CircularMeta("XYZ/2021/CIR/001", date(2021, 6, 1), "Wallet Limits", ("p1",), ())
    c2 = CircularMeta("XYZ/2023/CIR/002", date(2023, 6, 1), "Rural Cash", ("p3",), ())
    c3 = CircularMeta(
        "XYZ/2025/CIR/003",
        date(2025, 6, 10),
        "Wallet Limits",
        ("p2",),
        (SupersessionLink("XYZ/2025/CIR/003", "XYZ/2021/CIR/001", "supersedes"),),
    )
    chain = SupersessionChain([c1, c2, c3])

    p1 = PageInput(
        circular_no="XYZ/2021/CIR/001",
        page_id="p1",
        page_num=1,
        text=(
            "XYZ Regulatory Directive\n"
            "Digital Wallet Per-Transaction Limit: INR 20,000.\n"
            "| Tier | KYC Category | Maximum Balance |\n"
            "| --- | --- | --- |\n"
            "| Tier 2 | Video KYC | INR 50,000 |"
        ),
    )
    p2 = PageInput(
        circular_no="XYZ/2025/CIR/003",
        page_id="p2",
        page_num=2,
        text=(
            "XYZ Regulatory Directive\n"
            "Digital Wallet Per-Transaction Limit: INR 75,000.\n"
            "| Tier | KYC Category | Maximum Balance |\n"
            "| --- | --- | --- |\n"
            "| Tier 1 | Minimum KYC | INR 25,000 |\n"
            "| Tier 2 | Video KYC | INR 2,00,000 |"
        ),
    )
    p3 = PageInput(
        circular_no="XYZ/2023/CIR/002",
        page_id="p3",
        page_num=1,
        text="XYZ Regulatory Directive\nRural Branch Cash Limit: INR 12 lakh.",
    )
    pages_by_cno = {
        "XYZ/2021/CIR/001": [p1],
        "XYZ/2023/CIR/002": [p3],
        "XYZ/2025/CIR/003": [p2],
    }

    hit_v2 = RetrievalHit(
        chunk=Chunk("p2::p0", "XYZ/2025/CIR/003", "p2", 2, p2.text, "page"),
        score=9.5,
        status="current",
    )
    ans = ExtractiveAnswerer()

    # 1. Prose value + replaced value + citations
    r_prose = ans.answer(
        "What is the digital wallet per-transaction limit?",
        hits=[hit_v2],
        chain=chain,
        pages_by_circular=pages_by_cno,
    )
    assert r_prose.is_not_found is False
    assert r_prose.answer == "INR 75,000"
    assert r_prose.replaced_value == "INR 20,000"
    assert r_prose.citations[0].format() == "[XYZ/2025/CIR/003, p. 2]"
    assert r_prose.replaced_citation is not None
    assert r_prose.replaced_citation.format() == "[XYZ/2021/CIR/001, p. 1]"

    # 2. Table row extraction by Tier
    r_tbl = ans.answer(
        "What is the maximum balance for Tier 2 digital wallet accounts?",
        hits=[hit_v2],
        chain=chain,
        pages_by_circular=pages_by_cno,
    )
    assert r_tbl.answer == "INR 2,00,000"
    assert r_tbl.replaced_value == "INR 50,000"

    # 3. What-changed formatting
    r_chg = ans.answer(
        "What changed for the digital wallet per-transaction limit?",
        hits=[hit_v2],
        chain=chain,
        pages_by_circular=pages_by_cno,
    )
    assert "INR 75,000" in r_chg.answer and "INR 20,000" in r_chg.answer

    # 4. Abstention on ungrounded question mentioning corpus regulator acronym ("XYZ")
    #    (proves dynamic boilerplate filtering works for ANY regulator without hardcoding)
    r_nf = ans.answer(
        "What is the XYZ maritime hull reinsurance retention ratio?",
        hits=[hit_v2],
        chain=chain,
        pages_by_circular=pages_by_cno,
    )
    assert r_nf.is_not_found is True
    assert r_nf.answer == "not found"
    assert r_nf.citations == ()

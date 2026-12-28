"""Tests for chunkers, BM25 (including Hindi expansion), and CircularRetriever status filter."""

from __future__ import annotations

from datetime import date

import pytest

from inforce.links.chain import SupersessionChain
from inforce.models import CircularMeta, SupersessionLink
from inforce.retrieve.bm25 import BM25Index, tokenize
from inforce.retrieve.chunkers import (
    HeadingParagraphChunker,
    PageInput,
    TableAwareChunker,
    WholePageChunker,
    get_chunker,
)
from inforce.retrieve.retriever import CircularRetriever

SAMPLE_PAGE_TEXT = """# AUTHORITY HEADER
Circular No.: REG/2025/CIR/002
Subject: Digital Wallet Norms

## 1. Core Mandate
All regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 75,000.

## 2. Balance Schedule
| Tier | KYC Category | Maximum Balance |
| --- | --- | --- |
| Tier 1 | Minimum KYC | INR 25,000 |
| Tier 2 | Video KYC | INR 2,00,000 |

Compliance officers must archive attestations quarterly.
"""


def test_chunkers_page_paragraph_and_table_aware() -> None:
    page = PageInput(
        circular_no="REG/2025/CIR/002",
        page_id="doc_p1",
        page_num=1,
        text=SAMPLE_PAGE_TEXT,
        title="Digital Wallet Norms",
    )

    page_chunks = WholePageChunker().chunk([page])
    assert len(page_chunks) == 1
    assert page_chunks[0].chunk_type == "page"
    assert page_chunks[0].circular_no == "REG/2025/CIR/002"

    para_chunks = HeadingParagraphChunker(max_chars=250).chunk([page])
    assert len(para_chunks) >= 3
    assert all(c.chunk_type == "paragraph" for c in para_chunks)
    assert any("Digital Wallet Norms" in c.text for c in para_chunks)

    table_chunks = TableAwareChunker().chunk([page])
    tables = [c for c in table_chunks if c.chunk_type == "table"]
    assert len(tables) == 1
    assert "| Tier 1 | Minimum KYC | INR 25,000 |" in tables[0].text
    assert "| Tier 2 | Video KYC | INR 2,00,000 |" in tables[0].text
    assert "Balance Schedule" in tables[0].heading


def test_table_aware_chunker_detects_aligned_ocr_tables() -> None:
    aligned = (
        "## Penalty Table\n"
        "Slab    Duration         Daily Penalty\n"
        "Slab A  1 to 15 days     INR 1,000\n"
        "Slab B  16 to 45 days    INR 2,500\n\n"
        "General footnote text.\n"
    )
    page = PageInput(circular_no="REG/2024/CIR/010", page_id="p1", page_num=1, text=aligned)
    chunks = TableAwareChunker().chunk([page])
    tables = [c for c in chunks if c.chunk_type == "table"]
    assert len(tables) == 1
    assert "Slab B" in tables[0].text


def test_get_chunker_registry() -> None:
    assert isinstance(get_chunker("page"), WholePageChunker)
    assert isinstance(get_chunker("paragraph"), HeadingParagraphChunker)
    assert isinstance(get_chunker("table"), TableAwareChunker)
    with pytest.raises(ValueError):
        get_chunker("unknown_chunker")


def test_bm25_generic_unicode_tokenization() -> None:
    toks = tokenize("What is the digital wallet per-transaction limit?")
    assert "wallet" in toks and "transaction" in toks and "limit" in toks

    hi_toks = tokenize("डिजिटल वॉलेट लेनदेन सीमा")
    assert "डिजिटल" in hi_toks and "वॉलेट" in hi_toks

    idx = BM25Index([
        "Digital Wallet Per-Transaction Limit: 75,000.",
        "Rural Branch Overnight Cash Retention Limit: 24 lakh.",
        "डिजिटल वॉलेट के लिए अधिकतम सीमा 75,000 है।",
    ])
    en_scores = idx.score_all("digital wallet transaction limit")
    assert en_scores[0] > en_scores[1] > 0.0
    hi_scores = idx.score_all("डिजिटल वॉलेट सीमा")
    assert hi_scores[2] > 0.0 and hi_scores[0] == 0.0


def test_retriever_status_filter_on_off_and_as_of() -> None:
    c1 = CircularMeta("REG/2021/CIR/001", date(2021, 6, 1), "Wallet Limits", ("p1",), ())
    c2 = CircularMeta(
        "REG/2025/CIR/002",
        date(2025, 6, 10),
        "Wallet Limits",
        ("p2",),
        (SupersessionLink("REG/2025/CIR/002", "REG/2021/CIR/001", "supersedes"),),
    )
    chain = SupersessionChain([c1, c2])
    pages = [
        PageInput(
            circular_no="REG/2021/CIR/001",
            page_id="p1",
            page_num=1,
            text="Digital Wallet Per-Transaction Limit: INR 20,000. Full-KYC digital wallet limit.",
            title="Wallet Limits",
        ),
        PageInput(
            circular_no="REG/2025/CIR/002",
            page_id="p2",
            page_num=1,
            text="Digital Wallet Per-Transaction Limit: INR 75,000.",
            title="Wallet Limits",
        ),
    ]
    chunks = WholePageChunker().chunk(pages)
    retriever = CircularRetriever(chunks=chunks, chain=chain)

    # Filter OFF returns superseded circular as well (and here v1 even has extra matching terms!)
    hits_off = retriever.search("digital wallet full-KYC limit", top_k=5, filter_superseded=False)
    cnos_off = [h.chunk.circular_no for h in hits_off]
    assert "REG/2021/CIR/001" in cnos_off
    assert hits_off[0].chunk.circular_no == "REG/2021/CIR/001"
    assert hits_off[0].status == "superseded"

    # Filter ON excludes superseded v1 and returns only current v2
    hits_on = retriever.search("digital wallet full-KYC limit", top_k=5, filter_superseded=True)
    assert [h.chunk.circular_no for h in hits_on] == ["REG/2025/CIR/002"]
    assert hits_on[0].status == "current"

    # Historical as_of date makes v1 current and excludes not-yet-effective v2
    hits_hist = retriever.search(
        "digital wallet full-KYC limit",
        top_k=5,
        as_of=date(2022, 1, 15),
        filter_superseded=True,
    )
    assert [h.chunk.circular_no for h in hits_hist] == ["REG/2021/CIR/001"]
    assert hits_hist[0].status == "current"

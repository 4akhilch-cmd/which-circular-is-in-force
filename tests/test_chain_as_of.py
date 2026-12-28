"""Tests for SupersessionChain construction, status resolution, and as_of queries."""

from __future__ import annotations

from datetime import date

from inforce.links.chain import SupersessionChain, build_chain_from_pages
from inforce.models import CircularMeta, PageText, SupersessionLink


def _sample_chain() -> SupersessionChain:
    c1 = CircularMeta(
        circular_no="REG/2021/CIR/001",
        issue_date=date(2021, 4, 1),
        title="Wallet Limits",
        pages=("d1_p1",),
        links=(),
    )
    c2 = CircularMeta(
        circular_no="REG/2023/CIR/002",
        issue_date=date(2023, 5, 15),
        title="Wallet Limits",
        pages=("d2_p1",),
        links=(
            SupersessionLink("REG/2023/CIR/002", "REG/2021/CIR/001", "supersedes"),
        ),
    )
    c3 = CircularMeta(
        circular_no="REG/2024/CIR/003",
        issue_date=date(2024, 11, 1),
        title="Wallet Limits",
        pages=("d3_p1",),
        links=(
            SupersessionLink("REG/2024/CIR/003", "REG/2023/CIR/002", "amends"),
        ),
    )
    return SupersessionChain([c1, c2, c3])


def test_chain_latest_status_and_lineage() -> None:
    chain = _sample_chain()
    assert chain.status("REG/2021/CIR/001") == "superseded"
    assert chain.status("REG/2023/CIR/002") == "amended"
    assert chain.status("REG/2024/CIR/003") == "current"
    assert chain.status("REG/9999/CIR/999") == "unknown"

    assert chain.is_superseded("REG/2021/CIR/001") is True
    assert chain.is_in_force("REG/2021/CIR/001") is False
    # Both amended base circular and amending circular remain in force
    assert chain.is_in_force("REG/2023/CIR/002") is True
    assert chain.is_in_force("REG/2024/CIR/003") is True
    assert chain.in_force_circulars() == ["REG/2023/CIR/002", "REG/2024/CIR/003"]

    assert chain.chain_for("REG/2023/CIR/002") == [
        "REG/2021/CIR/001",
        "REG/2023/CIR/002",
        "REG/2024/CIR/003",
    ]
    assert [l.target_circular for l in chain.predecessors("REG/2023/CIR/002")] == ["REG/2021/CIR/001"]
    assert [l.source_circular for l in chain.successors("REG/2021/CIR/001")] == ["REG/2023/CIR/002"]


def test_chain_as_of_point_in_time_transitions() -> None:
    chain = _sample_chain()

    # Before any circular was issued
    d0 = date(2021, 1, 1)
    assert chain.status("REG/2021/CIR/001", as_of=d0) == "not_yet_effective"
    assert chain.in_force_circulars(as_of=d0) == []

    # After v1, before v2 -> v1 is current, v2 and v3 not yet effective
    d1 = date(2022, 6, 1)
    assert chain.status("REG/2021/CIR/001", as_of=d1) == "current"
    assert chain.status("REG/2023/CIR/002", as_of=d1) == "not_yet_effective"
    assert chain.in_force_circulars(as_of=d1) == ["REG/2021/CIR/001"]

    # On exact v2 effective date -> v1 superseded, v2 current, v3 not yet effective
    d2 = date(2023, 5, 15)
    assert chain.status("REG/2021/CIR/001", as_of=d2) == "superseded"
    assert chain.status("REG/2023/CIR/002", as_of=d2) == "current"
    assert chain.status("REG/2024/CIR/003", as_of=d2) == "not_yet_effective"
    assert chain.in_force_circulars(as_of=d2) == ["REG/2023/CIR/002"]

    # After v3 amendment -> v2 amended, v3 current
    d3 = date(2025, 1, 1)
    assert chain.status("REG/2023/CIR/002", as_of=d3) == "amended"
    assert chain.status("REG/2024/CIR/003", as_of=d3) == "current"


def test_build_chain_from_pages_without_known_numbers_metadata() -> None:
    """Two-pass linking must resolve noisy OCR references strictly from discovered pages."""
    pages_by_doc = {
        "doc_0000": [
            PageText(
                page_id="p1",
                reader_name="fake",
                text=(
                    "Circular No.: REG/2021/CIR/001\n"
                    "Effective Date: 2021-06-01\n"
                    "Subject: Test Cap\n"
                    "Cap: INR 10,000."
                ),
            )
        ],
        "doc_0001": [
            PageText(
                page_id="p2",
                reader_name="fake",
                text=(
                    "Circular No.: REG / 2023 / CIR / 0O2\n"
                    "Effective Date: 2023-07-01\n"
                    "Subject: Test Cap\n"
                    "Issued in supersession of REG / 2021 / CIR / 00l dated 2021-06-01.\n"
                    "Also mentions unknown XYZ/1999/CIR/999 which must not be fabricated."
                ),
            )
        ],
    }

    # Note: known_numbers is NOT supplied — discovery must happen purely from page text.
    chain, doc_to_cno = build_chain_from_pages(pages_by_doc)
    assert doc_to_cno == {
        "doc_0000": "REG/2021/CIR/001",
        "doc_0001": "REG/2023/CIR/002",
    }
    assert chain.status("REG/2021/CIR/001") == "superseded"
    assert chain.status("REG/2023/CIR/002") == "current"
    assert "XYZ/1999/CIR/999" not in chain.circulars
    assert chain.status("REG/2021/CIR/001", as_of=date(2022, 1, 1)) == "current"

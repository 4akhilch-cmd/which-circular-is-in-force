"""Tests for regulatory signal extraction and OCR-tolerant fuzzy matching."""

from __future__ import annotations

from datetime import date

from inforce.links.extract import (
    extract_circular_number,
    extract_issue_date,
    extract_page_signals,
    extract_raw_references,
    extract_title,
    parse_date_string,
)
from inforce.links.fuzzy import (
    canonicalize_numeric_segments,
    fold_ocr_confusables,
    levenshtein,
    match_known_circular,
    normalize_circular_text,
)


def test_normalize_and_confusable_folding() -> None:
    assert normalize_circular_text(" mfca / 2023 / cir / 002. ") == "MFCA/2023/CIR/002"
    assert fold_ocr_confusables("MFCA / 2023 / CIR / 0O2") == fold_ocr_confusables("MFCA/2023/CIR/002")
    assert fold_ocr_confusables("MFCA-2023-CIR-0l5") == fold_ocr_confusables("MFCA/2023/CIR/015")
    assert canonicalize_numeric_segments("MFCA / 2O24 / CIR / 0lS") == "MFCA/2024/CIR/015"


def test_levenshtein_basics() -> None:
    assert levenshtein("ABC", "ABC") == 0
    assert levenshtein("", "ABC") == 3
    assert levenshtein("MFCA/2023/CIR/002", "MFCA/2023/CIR/003") == 1
    assert levenshtein("MFCA/2023/CIR/002", "MFCA/2023/CR/002") == 1


def test_fuzzy_match_known_circular_tolerates_ocr_noise() -> None:
    known = [
        "MFCA/2021/CIR/001",
        "MFCA/2023/CIR/002",
        "MFCA/2024/CIR/015",
        "MFCA/2025/CIR/030",
    ]
    assert match_known_circular("MFCA / 2023 / CIR / 0O2", known) == "MFCA/2023/CIR/002"
    assert match_known_circular("MFCA / 2024 / CIR / 0lS", known) == "MFCA/2024/CIR/015"
    # Single dropped character in prefix/code within edit distance <= 2
    assert match_known_circular("MFCA/2023/CR/002", known) == "MFCA/2023/CIR/002"
    # Exact match
    assert match_known_circular("MFCA/2021/CIR/001", known) == "MFCA/2021/CIR/001"


def test_fuzzy_match_never_fabricates_unknown_or_ambiguous_circular() -> None:
    known = ["MFCA/2021/CIR/001", "MFCA/2021/CIR/002"]
    # Completely unrelated reference must return None
    assert match_known_circular("XYZ/2019/DIR/999", known) is None
    # Equidistant ambiguity between 001 and 002 (003 is distance 1 from both) -> None
    assert match_known_circular("MFCA/2021/CIR/003", known) is None
    # Empty inputs
    assert match_known_circular("", known) is None
    assert match_known_circular("MFCA/2021/CIR/001", []) is None


def test_date_parsing_formats() -> None:
    assert parse_date_string("2024-03-20") == date(2024, 3, 20)
    assert parse_date_string("15 May 2023") == date(2023, 5, 15)
    assert parse_date_string("June 1st, 2021") == date(2021, 6, 1)
    assert parse_date_string("18/11/2024") == date(2024, 11, 18)
    assert parse_date_string("not a date") is None


def test_extract_signals_from_noisy_circular_page() -> None:
    text = """
    # MERIDIAN FINANCIAL & CREDIT AUTHORITY
    Circular No.: MFCA / 2024 / CIR / 0l3
    Effective Date: 18 November 2024
    Subject: Late Regulatory Filing Penalty Schedule
    Issued in partial modification of MFCA / 2023 / CIR / 0l2 dated 2023-04-01.
    Also issued in supersession of MFCA/2021/CIR/011.
    """
    signals = extract_page_signals(text)
    assert signals["circular_no"] == "MFCA/2024/CIR/013"
    assert signals["issue_date"] == date(2024, 11, 18)
    assert signals["title"] == "Late Regulatory Filing Penalty Schedule"
    refs = dict(signals["raw_refs"])
    assert "supersedes" in refs and refs["supersedes"] == "MFCA/2021/CIR/011"
    assert "amends" in refs and refs["amends"] == "MFCA/2023/CIR/0L2"


def test_extract_helpers_edge_cases() -> None:
    assert extract_circular_number("No ref here") is None
    assert extract_issue_date("No date here") is None
    assert extract_title("# ALL CAPS AUTHORITY\n## Priority Lending Rules\nBody") == "Priority Lending Rules"
    assert extract_raw_references("Master circular with no prior references.") == []

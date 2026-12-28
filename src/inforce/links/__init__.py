"""Circular metadata extraction, OCR-tolerant fuzzy matching, and supersession chains."""

from inforce.links.chain import SupersessionChain, build_chain_from_pages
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

__all__ = [
    "SupersessionChain",
    "build_chain_from_pages",
    "canonicalize_numeric_segments",
    "extract_circular_number",
    "extract_issue_date",
    "extract_page_signals",
    "extract_raw_references",
    "extract_title",
    "fold_ocr_confusables",
    "levenshtein",
    "match_known_circular",
    "normalize_circular_text",
    "parse_date_string",
]

"""Extract document/circular numbers, dates, titles, and supersession/amendment/repeal links."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from inforce.links.fuzzy import canonicalize_numeric_segments, normalize_circular_text

# 1. Classic 4-segment circular codes (tolerating OCR spaces, hyphen separators, or 1 dropped slash)
CIRCULAR_NO_PATTERN = re.compile(
    r"\b([A-Z]{2,8}\s*[/\-]?\s*[0-9OQDIlL|$]{4}\s*[/\-]\s*[A-Z0-9]{2,6}\s*[/\-]?\s*[0-9OQDIlL|SBZG?)]{2,5})\b"
)

# 2. Financial-year / departmental notification numbers (e.g. RBI/DOR/2026-27/340, RBI/2025-26/12)
FY_CIRCULAR_PATTERN = re.compile(
    r"\b([A-Z]{2,8}(?:/[A-Z0-9.\-()]{2,16}){0,2}/(?:19|20)\d{2}-\d{2,4}/\d{1,5})\b"
)

# 3. Dotted departmental ref numbers (e.g. DOR.HGG.GOV.No.284/29.67.001/2026-27)
DEPT_REF_PATTERN = re.compile(
    r"\b([A-Z]{2,8}(?:\.[A-Za-z0-9()]{1,12}){2,6}/[0-9.\-]{3,16}/(?:19|20)\d{2}(?:-\d{2,4})?)\b"
)

HEADER_CIRCULAR_PATTERN = re.compile(
    r"(?:Circular\s*(?:No\.?|Number)|Notification\s*No\.?|Ref\.?\s*No\.?)\s*[:\-]?\s*"
    r"([A-Z]{2,8}\s*[/\-]?\s*[0-9OQDIlL|$]{4}\s*[/\-]\s*[A-Z0-9]{2,6}\s*[/\-]?\s*[0-9OQDIlL|SBZG?)]{2,5})",
    re.IGNORECASE,
)

NAMED_INSTRUMENT_PATTERN = re.compile(
    r"\b((?:Reserve\s+Bank\s+of\s+India|Master\s+Direction|Master\s+Circular|"
    r"[A-Z][A-Za-z0-9&\-–() ]{4,110}?)\s*"
    r"(?:Directions?|Circulars?|Guidelines?|Regulations?|Notifications?|Order),?\s*(?:19|20)\d{2})\b"
)

SUPERSESSION_CUE = re.compile(
    r"(?:in\s+supersession\s+of|shall\s+supersede|supersedes|superseding|"
    r"in\s+replacement\s+of|shall\s+replace|replaces|replacing)"
    r"([^.\n;]{0,180})",
    re.IGNORECASE,
)

AMENDMENT_CUE = re.compile(
    r"(?:in\s+partial\s+modification\s+of|shall\s+(?:modify|amend)|"
    r"hereby\s+(?:modifies|amends)|amends|amending|modifies|modifying)"
    r"([^.\n;]{0,180})",
    re.IGNORECASE,
)

REPEAL_CUE = re.compile(
    r"(?:hereby\s+repeals?|shall\s+repeal|repeals|repealing|"
    r"hereby\s+rescinds?|shall\s+rescind|rescinds|rescinding|"
    r"hereby\s+withdraws?|shall\s+withdraw|withdraws|withdrawing)"
    r"([^.\n;]{0,180})",
    re.IGNORECASE,
)

PASSIVE_REPEAL_CUE = re.compile(
    r"([^.\n;]{8,180}?)\s+(?:is|are|shall\s+be|stands?)\s+(?:hereby\s+)?"
    r"(repealed|superseded|withdrawn|rescinded)\b",
    re.IGNORECASE,
)

DATE_LINE_CUE = re.compile(
    r"(?:Effective\s+Date|Issue\s+Date|Date|Dated)\s*[:\-]?\s*([^\n|]{6,32})",
    re.IGNORECASE,
)

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DMY_SLASH_RE = re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b")
_DMY_TEXT_RE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})\b")
_MDY_TEXT_RE = re.compile(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
_UNPARSED_REF_HINT_RE = re.compile(r"(?:\d{2,}|circular|direction|no\.?|ref\.?|/|\\)", re.IGNORECASE)


def parse_date_string(text: str) -> date | None:
    """Parse common document date formats into a datetime.date."""
    if not text:
        return None
    m = _ISO_DATE_RE.search(text)
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = _DMY_TEXT_RE.search(text)
    if m and m.group(2).lower() in _MONTHS:
        return _safe_date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    m = _MDY_TEXT_RE.search(text)
    if m and m.group(1).lower() in _MONTHS:
        return _safe_date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
    m = _DMY_SLASH_RE.search(text)
    if m:
        return _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    return None


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return datetime(year, month, day).date()
    except ValueError:
        return None


def extract_circular_number(text: str) -> str | None:
    """Extract the primary circular/notification number from page text."""
    header = text[:600]
    m = HEADER_CIRCULAR_PATTERN.search(header)
    if m:
        return canonicalize_numeric_segments(m.group(1))
    m = FY_CIRCULAR_PATTERN.search(header)
    if m:
        return normalize_circular_text(m.group(1))
    m = CIRCULAR_NO_PATTERN.search(header)
    if m:
        return canonicalize_numeric_segments(m.group(1))
    m = DEPT_REF_PATTERN.search(header)
    if m:
        return normalize_circular_text(m.group(1))
    for pat, canon in ((FY_CIRCULAR_PATTERN, False), (CIRCULAR_NO_PATTERN, True), (DEPT_REF_PATTERN, False)):
        m = pat.search(text)
        if m:
            return canonicalize_numeric_segments(m.group(1)) if canon else normalize_circular_text(m.group(1))
    return None


def extract_issue_date(text: str) -> date | None:
    """Extract the document issue/effective date from header text."""
    for match in DATE_LINE_CUE.finditer(text[:900]):
        parsed = parse_date_string(match.group(1))
        if parsed is not None:
            return parsed
    return parse_date_string(text[:900])


def extract_title(text: str) -> str:
    """Extract subject/title from a document page."""
    m = re.search(r"(?:Subject|Title)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("#*")
    headings: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                headings.append(title)
    for title in headings:
        if not title.isupper():
            return title
    return headings[0] if headings else ""


def _extract_targets_from_clause(clause: str) -> list[str]:
    """Extract circular codes or named instrument titles from a reference clause."""
    found: list[str] = []
    for pat in (FY_CIRCULAR_PATTERN, CIRCULAR_NO_PATTERN, DEPT_REF_PATTERN):
        for ref_m in pat.finditer(clause):
            raw = normalize_circular_text(ref_m.group(1))
            if raw not in found:
                found.append(raw)
    if found:
        return found

    for inst_m in NAMED_INSTRUMENT_PATTERN.finditer(clause):
        cleaned = re.sub(r"\s+", " ", inst_m.group(1)).strip(" ,;:'\"“”‘’")
        cleaned = re.sub(r"^(?:the|said)\s+", "", cleaned, flags=re.IGNORECASE)
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


def extract_raw_references(text: str) -> list[tuple[str, str]]:
    """Extract (relation, raw_ref) pairs for supersession, amendment, and repeal cues."""
    refs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(relation: str, raw: str) -> None:
        key = (relation, raw)
        if raw and key not in seen:
            seen.add(key)
            refs.append(key)

    for relation, pattern in (
        ("supersedes", SUPERSESSION_CUE),
        ("amends", AMENDMENT_CUE),
        ("repeals", REPEAL_CUE),
    ):
        for match in pattern.finditer(text):
            clause = match.group(1).strip()
            targets = _extract_targets_from_clause(clause)
            for target in targets:
                _add(relation, target)
            if not targets and clause and _UNPARSED_REF_HINT_RE.search(clause):
                snippet = re.sub(r"\s+", " ", clause)[:80].strip(" .,:;")
                _add(relation, snippet)

    for match in PASSIVE_REPEAL_CUE.finditer(text):
        clause = match.group(1).strip()
        verb = match.group(2).lower()
        relation = "supersedes" if verb == "superseded" else "repeals"
        for target in _extract_targets_from_clause(clause):
            _add(relation, target)

    return refs


def extract_page_signals(text: str) -> dict[str, Any]:
    """Extract all structural document signals from a single page's text."""
    return {
        "circular_no": extract_circular_number(text),
        "issue_date": extract_issue_date(text),
        "title": extract_title(text),
        "raw_refs": extract_raw_references(text),
    }

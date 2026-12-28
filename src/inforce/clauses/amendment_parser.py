"""Parse an amending regulatory direction (HTML or blocks) into an AmendmentDoc."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from inforce.clauses.amendment_ops import classify_instruction
from inforce.clauses.models import AmendmentDoc, AmendmentOp
from inforce.links.extract import parse_date_string
from inforce.loaders.rbi import block_page_numbers, extract_rbi_notification

_EFF_DATE_RE = re.compile(
    r"(?:come\s+into\s+(?:effect|force)|be\s+effective|take\s+effect)\s+"
    r"(?:from|on|with\s+effect\s+from)?\s*"
    r"([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s+\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_IMMEDIATE_EFF_RE = re.compile(r"come\s+into\s+(?:effect|force)\s+(?:with\s+)?immediate(?:ly|\s+effect)", re.IGNORECASE)
_BASE_TITLE_RE = re.compile(
    r"shall\s+(?:modify|amend)\s+(?:the\s+)?(.+?)(?:\s*,?\s*\(hereinafter|\s*,?\s+in\s+the\s+manner|\.)",
    re.IGNORECASE,
)
_LEAD_IN_RE = re.compile(
    r"(?:in\s+the\s+manner\s+(?:as\s+)?specified\s+below|in\s+the\s+following\s+manner|"
    r"shall\s+(?:modify|amend).*?(?:as\s+under|as\s+follows|below)\s*[:.\-–—]*$)",
    re.IGNORECASE,
)
_SIGNATORY_RE = re.compile(
    r"^\([A-Z][A-Za-z.\s]+\)\s*(?:\n\s*)?"
    r"(?:Chief General Manager|Executive Director|General Manager|Deputy Governor|Governor)",
)
_NUM_MARKER_RE = re.compile(r"^\((\d+)\)\s+(.+)$")
_DOT_MARKER_RE = re.compile(r"^(\d+)\.\s+(.+)$")
_ROMAN_MARKER_RE = re.compile(r"^\((x{0,2}(?:ix|iv|v?i{0,3}))\)\s+(.+)$", re.IGNORECASE)
_ALPHA_SUB_RE = re.compile(r"^\(([a-z])\)\s+(.+)$")
_DIRECTIVE_CUE_RE = re.compile(
    r"(?:the\s+said\s+directions|said\s+master\s+direction|principal\s+directions|"
    r"\bshall\s+be\s+(?:deleted|omitted|inserted|substituted|replaced|renamed|added|amended|modified)\b|"
    r"^(?:for\s+the\s+proviso|after\s+(?:paragraph|sub-?paragraph|clause|chapter)|"
    r"title\s+of\s+chapter|in\s+(?:paragraphs?|sub-?paragraphs?|clauses?)|"
    r"(?:paragraphs?|sub-?paragraphs?|clauses?)\s+\d))",
    re.IGNORECASE,
)
_SCOPE_ONLY_RE = re.compile(
    r"^in\s+(?:paragraphs?|sub-?paragraphs?|clauses?|chapter)\b.+?[:\-–—]\s*$",
    re.IGNORECASE,
)
_ROMAN_MAP = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10,
              "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15, "xvi": 16, "xvii": 17, "xviii": 18, "xix": 19, "xx": 20}


def extract_effective_date(blocks: list[tuple[str, str, int]], issue_date: date | None) -> date | None:
    """Extract effective date from amendment preamble/short-title blocks."""
    for _, text, _ in blocks[:15]:
        if m := _EFF_DATE_RE.search(text):
            parsed = parse_date_string(m.group(1))
            if parsed:
                return parsed
        if _IMMEDIATE_EFF_RE.search(text) and issue_date is not None:
            return issue_date
    return None


def extract_base_title(blocks: list[tuple[str, str, int]]) -> str | None:
    """Extract title of the modified base document from the modification clause."""
    for _, text, _ in blocks[:15]:
        if m := _BASE_TITLE_RE.search(text):
            return re.sub(r"\s+", " ", m.group(1)).strip(" ,;.")
    return None


def _match_list_marker(text: str, style: str | None) -> tuple[str, int, str] | None:
    """Match a top-level list marker `(1)`, `(i)`, or `1.` returning (style, number, body)."""
    if style in (None, "paren_num"):
        if m := _NUM_MARKER_RE.match(text):
            return ("paren_num", int(m.group(1)), m.group(2).strip())
    if style in (None, "roman"):
        if m := _ROMAN_MARKER_RE.match(text):
            val = _ROMAN_MAP.get(m.group(1).lower())
            if val is not None:
                return ("roman", val, m.group(2).strip())
    if style in (None, "dot_num"):
        if m := _DOT_MARKER_RE.match(text):
            return ("dot_num", int(m.group(1)), m.group(2).strip())
    return None


def _find_amendment_start(blocks: list[tuple[str, str, int]]) -> int:
    """Find the block index immediately after the 'modify ... as specified below' lead-in."""
    for idx, (_, text, _) in enumerate(blocks[:25]):
        if _LEAD_IN_RE.search(text.strip()):
            return idx + 1
    for idx, (_, text, _) in enumerate(blocks):
        hit = _match_list_marker(text.strip(), None)
        if hit and hit[1] == 1 and _DIRECTIVE_CUE_RE.search(hit[2]):
            return idx
    return 0


def _split_instructions(
    blocks: list[tuple[str, str, int]],
) -> list[tuple[int, str, int, list[tuple[str, str, int]]]]:
    """Split amendment body blocks into (op_num, instruction_text, page, payload_blocks)."""
    start = _find_amendment_start(blocks)
    entries: list[tuple[int, str, int, list[tuple[str, str, int]]]] = []
    style: str | None = None
    expected = 1

    for cls, raw_text, page in blocks[start:]:
        text = raw_text.strip()
        if not text:
            continue
        if entries and _SIGNATORY_RE.match(text):
            break

        hit = _match_list_marker(text, style)
        is_new = False
        if hit is not None:
            m_style, num, body = hit
            has_cue = bool(_DIRECTIVE_CUE_RE.search(body))
            if not entries and num == 1 and has_cue:
                style, is_new = m_style, True
            elif entries and has_cue and (num in {expected, expected + 1} or "said directions" in body.lower()):
                is_new = True
        if is_new and hit is not None:
            _, num, body = hit
            entries.append((num, body, page, []))
            expected = num + 1
        elif entries:
            entries[-1][3].append((cls, text, page))
    return entries


def _expand_scoped_entries(
    entries: list[tuple[int, str, int, list[tuple[str, str, int]]]],
) -> list[tuple[str, int, list[tuple[str, str, int]]]]:
    """Expand parent scope headers (e.g. 'In paragraph 12, -') with (a)/(b) sub-instructions."""
    expanded: list[tuple[str, int, list[tuple[str, str, int]]]] = []
    for _, instr, page, payload in entries:
        if not (_SCOPE_ONLY_RE.match(instr) and payload and _ALPHA_SUB_RE.match(payload[0][1])):
            expanded.append((instr, page, payload))
            continue
        prefix = instr.rstrip(" :-–—")
        sub_items: list[tuple[str, int, list[tuple[str, str, int]]]] = []
        for cls, txt, pg in payload:
            m = _ALPHA_SUB_RE.match(txt)
            if m and _DIRECTIVE_CUE_RE.search(m.group(2)):
                sub_items.append((f"{prefix}, {m.group(2).strip()}", pg, []))
            elif sub_items:
                sub_items[-1][2].append((cls, txt, pg))
        expanded.extend(sub_items or [(instr, page, payload)])
    return expanded


def parse_amendment_blocks(
    blocks: list[tuple[str, str, int]],
    *,
    source_file: str,
    circular_no: str | None = None,
    issue_date: date | None = None,
    base_id: str | None = None,
) -> AmendmentDoc:
    """Parse (css_class, text, page) blocks of an amending direction into AmendmentDoc."""
    eff_date = extract_effective_date(blocks, issue_date)
    base_title = extract_base_title(blocks)
    raw_entries = _split_instructions(blocks)
    expanded = _expand_scoped_entries(raw_entries)
    ops: list[AmendmentOp] = [
        classify_instruction(i, instr, payload, page=pg, source_file=source_file)
        for i, (instr, pg, payload) in enumerate(expanded, start=1)
    ]
    return AmendmentDoc(
        source_file=source_file,
        circular_no=circular_no,
        issue_date=issue_date,
        effective_date=eff_date,
        base_title=base_title,
        base_id=base_id,
        operations=tuple(ops),
    )


def parse_amendment_pages(
    pages: list[tuple[int, str]],
    *,
    source_file: str = "<memory>",
    circular_no: str | None = None,
    issue_date: date | None = None,
    base_id: str | None = None,
) -> AmendmentDoc:
    """Parse explicit (page_num, page_text) tuples of an amendment into AmendmentDoc."""
    blocks: list[tuple[str, str, int]] = []
    for page_num, page_text in pages:
        for para in re.split(r"\n\s*\n", page_text):
            for line in para.splitlines():
                stripped = line.strip()
                if stripped:
                    blocks.append(("", stripped, page_num))
    return parse_amendment_blocks(
        blocks, source_file=source_file, circular_no=circular_no, issue_date=issue_date, base_id=base_id
    )


def parse_amendment_html(html_path: str | Path) -> AmendmentDoc:
    """Load an RBI amendment HTML file and parse it into an AmendmentDoc."""
    notif = extract_rbi_notification(html_path)
    pages = block_page_numbers([t for _, t in notif.blocks])
    triples = [(cls, txt, pg) for (cls, txt), pg in zip(notif.blocks, pages)]
    issue_d = date.fromisoformat(notif.issue_date) if notif.issue_date else None
    base_id = notif.base_links[0] if notif.base_links else None
    return parse_amendment_blocks(
        triples, source_file=notif.source_file, circular_no=notif.circular_no, issue_date=issue_d, base_id=base_id
    )

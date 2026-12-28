"""Rule-based classifiers turning individual amendment instructions into AmendmentOps."""

from __future__ import annotations

import re

from inforce.clauses.models import AmendmentOp
from inforce.clauses.normalize import (
    expand_para_range,
    normalize_chapter_key,
    normalize_para_id,
    strip_outer_quotes,
)

_ORDINAL_WORDS = r"(?:first|second|third|fourth|fifth|sixth|1st|2nd|3rd|4th|5th)"
_DEL_VERBS = r"(?:deleted|omitted|repealed|removed)"
_SUB_VERBS = r"(?:substituted|replaced)"
_QUOTED_DOUBLE_RE = re.compile(r'“([^”]+)”|"([^"]+)"')
_QUOTED_SINGLE_RE = re.compile(r"‘([^’]+)’|(?<!\w)'([^']+)'(?!\w)")
_PARA_RANGE_RE = re.compile(r"\b(?:paragraphs?|paras?\.?)\s+(\d+[A-Za-z]?)\s*(?:-|–|—|\bto\b)\s*(?:paragraphs?\s+)?(\d+[A-Za-z]?)\b", re.IGNORECASE)
_SUB_RANGE_RE = re.compile(r"\bsub-?paragraphs?\s*\(?(\d+[a-z]?)\)?\s*(?:-|–|—|\bto\b)\s*\(?(\d+[a-z]?)\)?\s+of\s+(?:paragraphs?|paras?\.?)\s+(\d+[A-Za-z]?)\b", re.IGNORECASE)
_PARA_LIST_RE = re.compile(r"\b(?:paragraphs?|paras?\.?)\s+(\d+[A-Za-z]?(?:\s*,\s*\d+[A-Za-z]?)*(?:\s+and\s+\d+[A-Za-z]?)+)\b", re.IGNORECASE)
_HIER_REF_RE = re.compile(r"(?:(?:sub-?clause|clause|sub-?paragraph|sub-?para)\s*\(?[A-Za-z0-9]+\)?\s+of\s+)*(?:paragraphs?|paras?\.?)\s*\d+[A-Za-z]?(?:\s*\([A-Za-z0-9]+\))*", re.IGNORECASE)
_CHAPTER_REF_RE = re.compile(r"\bchapter[\s:\-–—]+([IVXLCDM]+(?:\s*\([A-Za-z]\)|[A-Za-z])?(?:\s*[-–—]\s*[A-Za-z])?)(?=$|[\s.,;:–—\-])", re.IGNORECASE)
_RENAME_CH_RE = re.compile(r"(?:title\s+of\s+)?chapter[\s:\-–—]+([IVXLCDM]+(?:\s*\([A-Za-z]\)|[A-Za-z])?(?:\s*[-–—]\s*[A-Za-z])?).*?\b(?:shall\s+be\s+(?:substituted|replaced|renamed)|title.*?substituted)", re.IGNORECASE)
_PROVISO_SUB_RE = re.compile(rf"(?:for\s+the\s+(?:(?P<ord1>{_ORDINAL_WORDS})\s+)?proviso\s+to\s+(?P<ref1>.+?)(?:,\s*the\s+following|\s+of\s+the\s+said|\s+shall\s+be)|(?:the\s+)?(?:(?P<ord2>{_ORDINAL_WORDS})\s+)?proviso\s+to\s+(?P<ref2>.+?)\s+shall\s+be\s+{_SUB_VERBS})", re.IGNORECASE)
_PROVISO_DEL_RE = re.compile(rf"(?:the\s+)?(?:(?P<ord>{_ORDINAL_WORDS})\s+)?proviso\s+to\s+(?P<ref>.+?)\s+shall\s+be\s+{_DEL_VERBS}", re.IGNORECASE)
_INSERT_RE = re.compile(r"^(?P<pos>after|before)\s+(?P<ref>[^,]+?)(?:,\s*|\s+(?:the\s+following|a\s+new)\b).*?\bshall\s+be\s+(?:inserted|added)\b", re.IGNORECASE)
_INSERT_PROVISO_RE = re.compile(r"(?:at\s+the\s+end\s+of|after)\s+(?P<ref>.+?),.*?proviso\s+shall\s+be\s+(?:inserted|added)\b", re.IGNORECASE)
_SUB_NODE_FOR_RE = re.compile(r"^for\s+(?P<ref>.+?),\s*(?:the\s+following.*?shall\s+be\s+substituted|.*?shall\s+be\s+substituted)", re.IGNORECASE)
_SUB_NODE_SHALL_RE = re.compile(rf"^(?P<ref>.+?)\s+shall\s+be\s+{_SUB_VERBS}\s+(?:by|with|as)\b", re.IGNORECASE)
_DEL_TEXT_RE = re.compile(rf"^in\s+(?P<scope>.+?),\s*.*?(?:sentence|words?|phrase|expression|figure|figures|letters?|clause|portion).*?shall\s+be\s+{_DEL_VERBS}\b", re.IGNORECASE)
_SUB_WORDS_RE = re.compile(rf"^(?:in\s+(?P<scope>.+?),\s*.*?\bshall\s+be\s+{_SUB_VERBS}\b|for\s+the\s+(?:words?|figures?|expression|phrase|letters?|sentence)\b.*?\b(?:in|of)\s+(?P<scope2>.+?)(?:,|\s+the\s+(?:words?|figures?)).*?\bshall\s+be\s+{_SUB_VERBS}\b)", re.IGNORECASE)
_DEL_NODE_RE = re.compile(rf"^(?P<ref>.+?)\s+shall\s+be\s+{_DEL_VERBS}\b", re.IGNORECASE)


def extract_quoted_spans(text: str) -> list[str]:
    """Extract top-level quoted spans (double curly/straight, else single curly/straight)."""
    spans: list[tuple[int, int, str]] = []
    for m in _QUOTED_DOUBLE_RE.finditer(text):
        val = (m.group(1) if m.group(1) is not None else m.group(2)).strip()
        spans.append((m.start(), m.end(), val))
    for m in _QUOTED_SINGLE_RE.finditer(text):
        if any(s <= m.start() and m.end() <= e for s, e, _ in spans):
            continue
        val = (m.group(1) if m.group(1) is not None else m.group(2)).strip()
        if val.lower() in {"the said directions", "the directions", "said directions"}:
            continue
        spans.append((m.start(), m.end(), val))
    spans.sort(key=lambda item: item[0])
    return [val for _, _, val in spans]


def extract_targets(text: str) -> list[str]:
    """Extract canonical node IDs (single, range, list, or chapter) from an instruction fragment."""
    if m := _SUB_RANGE_RE.search(text):
        p = m.group(3)
        return expand_para_range(f"{p}({m.group(1)})", f"{p}({m.group(2)})")
    if m := _PARA_RANGE_RE.search(text):
        expanded = expand_para_range(m.group(1), m.group(2))
        if expanded:
            return expanded
    if m := _PARA_LIST_RE.search(text):
        parts = [p.strip() for p in re.split(r"\s*,\s*|\s+and\s+", m.group(1)) if p.strip()]
        if len(parts) >= 2:
            return [normalize_para_id(p) for p in parts]
    if m := _HIER_REF_RE.search(text):
        cid = normalize_para_id(m.group(0))
        return [cid] if cid else []
    if m := _CHAPTER_REF_RE.search(text):
        key = normalize_chapter_key(m.group(1))
        return [f"chapter:{key}"] if key else []
    return []


def _parse_rename_chapter(
    idx: int, instr: str, payload: tuple[tuple[str, str, int], ...], page: int, src: str
) -> AmendmentOp | None:
    if "title" not in instr.lower() and "renamed" not in instr.lower():
        return None
    m = _RENAME_CH_RE.search(instr)
    if not m:
        return None
    key = normalize_chapter_key(m.group(1))
    if not key:
        return None
    target = f"chapter:{key}"
    quotes = extract_quoted_spans(instr)
    new_title = quotes[-1] if quotes else (strip_outer_quotes(payload[0][1]) if payload else "")
    if not new_title:
        return AmendmentOp(idx, "unparsed", target, (target,), raw_instruction=instr, page=page, source_file=src, reason="chapter rename missing new title")
    return AmendmentOp(idx, "rename_chapter", target, (target,), new_text=new_title, raw_instruction=instr, page=page, source_file=src)


def _parse_proviso_op(
    idx: int, instr: str, payload: tuple[tuple[str, str, int], ...], page: int, src: str
) -> AmendmentOp | None:
    if "proviso" not in instr.lower():
        return None
    if m := _PROVISO_DEL_RE.search(instr):
        targets = extract_targets(m.group("ref"))
        if not targets:
            return None
        return AmendmentOp(idx, "delete_proviso", targets[0], tuple(targets), proviso_ordinal=(m.group("ord") or "").lower() or None, raw_instruction=instr, page=page, source_file=src)
    if m := _PROVISO_SUB_RE.search(instr):
        ref = m.group("ref1") or m.group("ref2") or ""
        ord_word = (m.group("ord1") or m.group("ord2") or "").lower() or None
        targets = extract_targets(ref)
        if not targets:
            return None
        quotes = extract_quoted_spans(instr)
        new_text = "\n".join(strip_outer_quotes(t) for _, t, _ in payload).strip() if payload else (quotes[-1] if quotes else "")
        if not new_text:
            return AmendmentOp(idx, "unparsed", targets[0], tuple(targets), proviso_ordinal=ord_word, raw_instruction=instr, page=page, source_file=src, reason="substitute proviso missing replacement text")
        return AmendmentOp(idx, "substitute_proviso", targets[0], tuple(targets), new_text=new_text, inserted_blocks=payload, proviso_ordinal=ord_word, raw_instruction=instr, page=page, source_file=src)
    if m := _INSERT_PROVISO_RE.search(instr):
        targets = extract_targets(m.group("ref"))
        quotes = extract_quoted_spans(instr)
        new_text = "\n".join(strip_outer_quotes(t) for _, t, _ in payload).strip() if payload else (quotes[-1] if quotes else "")
        if targets and new_text:
            return AmendmentOp(idx, "insert_proviso", targets[0], tuple(targets), new_text=new_text, inserted_blocks=payload, raw_instruction=instr, page=page, source_file=src)
    return None


def _parse_text_sub_or_del(
    idx: int, instr: str, payload: tuple[tuple[str, str, int], ...], page: int, src: str
) -> AmendmentOp | None:
    if m := _DEL_TEXT_RE.search(instr):
        targets = extract_targets(m.group("scope"))
        quotes = extract_quoted_spans(instr)
        if targets and quotes:
            return AmendmentOp(idx, "delete_text", targets[0], tuple(targets), old_text=quotes[0], new_text="", raw_instruction=instr, page=page, source_file=src)
    if m := _SUB_WORDS_RE.search(instr):
        scope = m.group("scope") or m.group("scope2") or ""
        targets = extract_targets(scope)
        quotes = extract_quoted_spans(instr)
        if targets and len(quotes) >= 2:
            return AmendmentOp(idx, "substitute_words", targets[0], tuple(targets), old_text=quotes[0], new_text=quotes[1], raw_instruction=instr, page=page, source_file=src)
    return None


def _parse_insert(
    idx: int, instr: str, payload: tuple[tuple[str, str, int], ...], page: int, src: str
) -> AmendmentOp | None:
    m = _INSERT_RE.search(instr)
    if not m:
        return None
    targets = extract_targets(m.group("ref"))
    if not targets:
        return None
    op_type = "insert_before" if m.group("pos").lower() == "before" else "insert_after"
    blocks = payload
    if not blocks:
        quotes = extract_quoted_spans(instr)
        if quotes:
            cls = "head" if targets[0].startswith("chapter:") else ""
            blocks = ((cls, strip_outer_quotes(quotes[-1]), page),)
    if not blocks:
        return AmendmentOp(idx, "unparsed", targets[0], tuple(targets), raw_instruction=instr, page=page, source_file=src, reason="insert instruction missing payload blocks")
    return AmendmentOp(idx, op_type, targets[0], tuple(targets), inserted_blocks=blocks, raw_instruction=instr, page=page, source_file=src)


def _parse_substitute_node(
    idx: int, instr: str, payload: tuple[tuple[str, str, int], ...], page: int, src: str
) -> AmendmentOp | None:
    m = _SUB_NODE_FOR_RE.search(instr) or _SUB_NODE_SHALL_RE.search(instr)
    if not m:
        return None
    targets = extract_targets(m.group("ref"))
    if not targets:
        return None
    quotes = extract_quoted_spans(instr)
    new_text = "\n".join(strip_outer_quotes(t) for _, t, _ in payload).strip() if payload else (quotes[-1] if quotes else "")
    if not new_text and not payload:
        return AmendmentOp(idx, "unparsed", targets[0], tuple(targets), raw_instruction=instr, page=page, source_file=src, reason="substitute instruction missing replacement text")
    return AmendmentOp(idx, "substitute_node", targets[0], tuple(targets), new_text=new_text, inserted_blocks=payload, raw_instruction=instr, page=page, source_file=src)


def _parse_delete(
    idx: int, instr: str, payload: tuple[tuple[str, str, int], ...], page: int, src: str
) -> AmendmentOp | None:
    m = _DEL_NODE_RE.search(instr)
    if not m:
        return None
    targets = extract_targets(m.group("ref"))
    if not targets:
        return None
    return AmendmentOp(idx, "delete", targets[0], tuple(targets), raw_instruction=instr, page=page, source_file=src)


def classify_instruction(
    idx: int,
    instruction: str,
    payload: list[tuple[str, str, int]],
    *,
    page: int,
    source_file: str,
) -> AmendmentOp:
    """Classify a single amendment instruction + payload blocks into an AmendmentOp."""
    cleaned = re.sub(r"\s+", " ", instruction).strip()
    p_tuple = tuple(payload)
    for fn in (
        _parse_rename_chapter,
        _parse_proviso_op,
        _parse_text_sub_or_del,
        _parse_insert,
        _parse_substitute_node,
        _parse_delete,
    ):
        op = fn(idx, cleaned, p_tuple, page, source_file)
        if op is not None:
            return op
    best_targets = tuple(extract_targets(cleaned))
    best = best_targets[0] if best_targets else ""
    return AmendmentOp(
        index=idx,
        op_type="unparsed",
        target=best,
        target_ids=best_targets,
        inserted_blocks=p_tuple,
        raw_instruction=cleaned,
        page=page,
        source_file=source_file,
        reason="unrecognized amendment instruction syntax",
    )

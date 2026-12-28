"""Generic candidate sentence/table-row extraction and scoring for the CPU baseline."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from inforce.answer.base import strip_as_of_clause
from inforce.retrieve.bm25 import _STOPWORDS, singularize, tokenize

# Strictly generic question/temporal glue words (no domain- or template-specific terms)
_GENERIC_QUERY_WORDS = frozenset(
    {
        "what", "which", "who", "when", "where", "why", "how", "much", "many",
        "is", "are", "was", "were", "be", "been", "does", "do", "did", "has", "have",
        "the", "a", "an", "of", "for", "to", "in", "on", "at", "by", "as", "with",
        "from", "under", "per", "about", "into", "between", "current", "currently",
        "latest", "previous", "replaced", "superseded", "old", "new", "changed",
        "change", "date", "effective", "document", "section", "page", "value",
        "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "december",
    }
)

_RAW_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[./\-][A-Za-z0-9]+)*|(?:[^\W\d_]|[\u0300-\u036F\u0900-\u0D7F])+(?:-(?:[^\W\d_]|[\u0300-\u036F\u0900-\u0D7F])+)*",
    re.UNICODE,
)
_TABLE_SEP_RE = re.compile(r"^\|[\s\-:|]+\|$")
_MULTI_SPACE_SPLIT = re.compile(r"\s{2,}")
_HEADING_LINE_RE = re.compile(r"^(?:#{1,4}\s+|\d+(?:\.\d+)?\.\s+[A-Z])")
_HEADER_META_RE = re.compile(
    r"^(?:Document|(?:Circular|Notification)(?:\s+(?:No\.?|Number))?|Ref\.?\s*No\.?|Effective\s+Date|Issue\s+Date|Date|Dated|"
    r"Subject|Title|Status)\s*[:\-]",
    re.IGNORECASE,
)
_ROW_LABEL_RE = re.compile(r"[a-z]+ (?:\d{1,3}|[a-z]|[ivx]{1,4})")
_HAS_DIGIT_RE = re.compile(r"\d")
_PURE_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$|^\d{1,2}[/.]\d{1,2}[/.]\d{4}$")


# Large enough that a row the question names beats prose on another page.
_ROW_LABEL_BONUS = 10.0


@dataclass(frozen=True)
class Candidate:
    """A scoreable prose sentence or table row paired with section/table context."""

    text: str
    value: str | None
    context: str
    is_table_row: bool


def _bigrams(tokens: list[str]) -> set[str]:
    return {f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)}


def _query_terms(
    query: str,
    ignore: frozenset[str] | set[str],
    salient_only: bool,
) -> list[set[str]]:
    cleaned = strip_as_of_clause(query)
    raw = _RAW_TOKEN_RE.findall(cleaned.lower())
    groups: list[set[str]] = []
    for tok in raw:
        if tok in _STOPWORDS or _PURE_DATE_RE.fullmatch(tok):
            continue
        if salient_only and (tok in ignore or (len(tok) == 1 and not tok.isdigit())):
            continue
        forms = {tok, singularize(tok)}
        if "/" in tok or "-" in tok:
            for part in re.split(r"[/\-]", tok):
                if part and part not in _STOPWORDS and (not salient_only or part not in ignore):
                    forms.add(part)
                    forms.add(singularize(part))
        groups.append(forms)
    return groups


def query_concept_groups(query: str, extra_generic: set[str] | None = None) -> list[set[str]]:
    """Return salient query term groups for generic grounding checks."""
    ignore = _GENERIC_QUERY_WORDS | extra_generic if extra_generic else _GENERIC_QUERY_WORDS
    return _query_terms(query, ignore=ignore, salient_only=True)


def extract_concise_span(line: str) -> str | None:
    """Extract a concise value span structurally (table cell or 'Label: value'), generically."""
    stripped = line.strip()
    if stripped.startswith("|") and stripped.endswith("|"):
        cells = [c.strip() for c in stripped.strip("|").split("|") if c.strip()]
        if len(cells) >= 2:
            for cell in reversed(cells[1:]):
                if _HAS_DIGIT_RE.search(cell):
                    return cell
            return cells[-1]
        return None

    cols = [c.strip() for c in _MULTI_SPACE_SPLIT.split(stripped) if c.strip()]
    if len(cols) >= 2 and all(len(c) <= 45 for c in cols):
        for cell in reversed(cols[1:]):
            if _HAS_DIGIT_RE.search(cell):
                return cell

    if ":" in stripped:
        left, right = stripped.rsplit(":", 1)
        rhs = right.strip().rstrip(".")
        if rhs and len(rhs) <= 60 and len(left.strip()) >= 3:
            return rhs
    return None


def _names_this_row(row: str, question: str) -> bool:
    """True when the question names the row's own label, such as 'Band 2' or 'Slab B'."""
    cells = [c.strip().lower() for c in row.strip("|").split("|")]
    label = cells[0] if len(cells) > 1 else _MULTI_SPACE_SPLIT.split(row.lower())[0]
    return bool(_ROW_LABEL_RE.fullmatch(label)) and re.search(rf"\b{re.escape(label)}\b", question.lower()) is not None


def _is_table_row_line(line: str) -> bool:
    if line.startswith("|") and line.endswith("|"):
        return True
    cols = [c for c in _MULTI_SPACE_SPLIT.split(line) if c]
    if len(cols) >= 3 and all(len(c) <= 45 for c in cols):
        return True
    if len(cols) == 2 and all(len(c) <= 45 for c in cols) and bool(_HAS_DIGIT_RE.search(cols[1])):
        return True
    return False


def _is_bare_title(cand: Candidate) -> bool:
    """A short line with no value or full stop, which names the table under it."""
    return not cand.is_table_row and cand.value is None and len(cand.text) <= 90 and cand.text[-1] not in ".!?:;"


def _flush_prose(buf: list[str], context: str, out: list[Candidate]) -> None:
    if not buf:
        return
    merged = " ".join(buf).strip()
    buf.clear()
    if not merged:
        return
    out.append(Candidate(text=merged, value=extract_concise_span(merged), context=context, is_table_row=False))


def extract_candidates(text: str) -> list[Candidate]:
    """Parse page/chunk text into sentences and table rows with inherited heading context."""
    candidates: list[Candidate] = []
    doc_subject, section_heading, table_header = "", "", ""
    prose_buf: list[str] = []

    def ctx_prose() -> str:
        return f"{doc_subject} {section_heading}".strip()

    for line_raw in text.splitlines():
        line = line_raw.replace("**", "").strip()
        if not line:
            _flush_prose(prose_buf, ctx_prose(), candidates)
            continue
        if _TABLE_SEP_RE.fullmatch(line):
            continue
        if line.lower().startswith(("subject:", "title:")):
            _flush_prose(prose_buf, ctx_prose(), candidates)
            doc_subject = line.split(":", 1)[1].strip()
            continue
        if _HEADING_LINE_RE.match(line):
            _flush_prose(prose_buf, ctx_prose(), candidates)
            cleaned_h = line.lstrip("#").strip()
            if line.startswith("# ") and not doc_subject:
                doc_subject = cleaned_h
            else:
                section_heading, table_header = cleaned_h, ""
            continue
        if _HEADER_META_RE.match(line):
            _flush_prose(prose_buf, ctx_prose(), candidates)
            continue
        if " | " in line and not line.startswith("|"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2 and not doc_subject:
                doc_subject = parts[1]
            if len(parts) >= 3:
                section_heading = parts[-1]
            continue
        if _is_table_row_line(line):
            if candidates and not prose_buf and _is_bare_title(candidates[-1]):
                section_heading = candidates.pop().text
            _flush_prose(prose_buf, ctx_prose(), candidates)
            span = extract_concise_span(line)
            if span is None or not _HAS_DIGIT_RE.search(line):
                table_header = line.replace("|", " ")
                continue
            ctx = " ".join(p for p in (doc_subject, section_heading, table_header) if p).strip()
            candidates.append(Candidate(text=line, value=span, context=ctx, is_table_row=True))
            continue

        if prose_buf and prose_buf[-1].endswith((".", "!", "?")):
            _flush_prose(prose_buf, ctx_prose(), candidates)
        prose_buf.append(line)
        if line.endswith((".", "!", "?")):
            _flush_prose(prose_buf, ctx_prose(), candidates)

    _flush_prose(prose_buf, ctx_prose(), candidates)
    return candidates


def best_line_and_value(
    text: str,
    query: str,
    extra_generic: set[str] | None = None,
) -> tuple[str, str | None, float]:
    """Score sentences and table rows using generic IDF-weighted token and bigram overlap."""
    cleaned_q = strip_as_of_clause(query)
    ignore = _GENERIC_QUERY_WORDS | extra_generic if extra_generic else _GENERIC_QUERY_WORDS
    all_groups = _query_terms(cleaned_q, ignore=ignore, salient_only=False)
    salient_groups = _query_terms(cleaned_q, ignore=ignore, salient_only=True)
    q_raw_toks = _RAW_TOKEN_RE.findall(cleaned_q.lower())
    q_bigrams = _bigrams(q_raw_toks)

    candidates = extract_candidates(text)
    if not candidates:
        return "", None, -1.0

    own_lists = [_RAW_TOKEN_RE.findall(c.text.lower()) for c in candidates]
    own_sets = [{t for t in toks} | {singularize(t) for t in toks} for toks in own_lists]
    ctx_lists = [_RAW_TOKEN_RE.findall(c.context.lower()) for c in candidates]
    ctx_sets = [
        ({t for t in toks} | {singularize(t) for t in toks}) - own
        for toks, own in zip(ctx_lists, own_sets)
    ]

    df: Counter[str] = Counter()
    for own, ctx in zip(own_sets, ctx_sets):
        df.update(own | ctx)
    n_pool = len(candidates)

    def local_idf(tok: str) -> float:
        return 1.0 + math.log((n_pool + 1.0) / (df.get(tok, 0) + 1.0))

    best_line, best_val, best_score = "", None, -1e9
    for cand, own_raw, own_toks, ctx_toks in zip(candidates, own_lists, own_sets, ctx_sets):
        score = 1.5 if cand.value is not None else 0.0
        for weight, ctx_w, groups in ((1.0, 0.35, all_groups), (1.5, 0.65, salient_groups)):
            for group in groups:
                own_hit = group & own_toks
                ctx_hit = group & ctx_toks
                if own_hit:
                    score += weight * max(local_idf(t) for t in own_hit)
                elif ctx_hit:
                    score += ctx_w * max(local_idf(t) for t in ctx_hit)

        # Generic adjacent-token bigram match (handles e.g. "section 4", "tier 2", "plan b")
        cand_bigrams = _bigrams(own_raw)
        if q_bigrams and cand_bigrams:
            bg_hits = q_bigrams & cand_bigrams
            score += 2.2 * len(bg_hits)
        if cand.is_table_row and _names_this_row(cand.text, cleaned_q):
            score += _ROW_LABEL_BONUS

        if score > best_score:
            best_score, best_line, best_val = score, cand.text, cand.value

    return best_line, best_val, best_score

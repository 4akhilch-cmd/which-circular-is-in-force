"""Canonical reference normalization, range expansion, and text matching helpers."""

from __future__ import annotations

import re

_QUOTE_TRANSLATE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
_CHAPTER_KEY_RE = re.compile(
    r"^(?:chapter\s*[:\-–—]?\s*)?([IVXLCDM]+(?:\s*\([A-Za-z]\)|[A-Za-z])?(?:\s*[-–—]\s*[A-Za-z])?)$",
    re.IGNORECASE,
)
_CHAPTER_PREFIX_RE = re.compile(
    r"^chapter[\s:\-–—]+([IVXLCDM]+(?:\s*\([A-Za-z]\)|[A-Za-z])?(?:\s*[-–—]\s*[A-Za-z])?)(?=$|[\s.,;:–—\-])",
    re.IGNORECASE,
)
_COMPACT_PARA_RE = re.compile(
    r"^(?:paragraphs?|paras?\.?)\s*(\d+[A-Za-z]?(?:\s*\([A-Za-z0-9]+\))*)$",
    re.IGNORECASE,
)
_BARE_ID_RE = re.compile(r"^(\d+[A-Za-z]?(?:\([A-Za-z0-9]+\))*)$")
_SUB_CLAUSE_OF_RE = re.compile(
    r"(?:sub-?clause|clause|sub-?paragraph|sub-?para|paragraph|para)\s*\(?([A-Za-z0-9]+)\)?",
    re.IGNORECASE,
)
_PARA_NUM_SPLIT_RE = re.compile(r"^(\d+)([A-Za-z]?)$")
_PAREN_RANGE_RE = re.compile(r"^(\d+[A-Za-z]?)\((\d+)([a-z]?)\)$")
_PARENT_SUFFIX_RE = re.compile(r"\([^()]+\)$")


def normalize_for_match(text: str) -> str:
    """Normalize smart quotes, dashes, nbsp, and whitespace for robust text search."""
    return re.sub(r"\s+", " ", text.translate(_QUOTE_TRANSLATE)).strip()


def strip_outer_quotes(text: str) -> str:
    """Strip surrounding single or double (straight or curly) quotes cleanly."""
    cleaned = text.strip()
    pairs = (
        ('"', '"'), ('"', "\u201d"), ("\u201c", '"'), ("\u201c", "\u201d"),
        ("'", "'"), ("'", "\u2019"), ("\u2018", "'"), ("\u2018", "\u2019"),
    )
    changed = True
    while changed and len(cleaned) >= 2:
        changed = False
        for left, right in pairs:
            if cleaned.startswith(left) and cleaned.endswith(right):
                cleaned = cleaned[1:-1].strip()
                changed = True
    if cleaned.startswith(("\u201c", '"')) and cleaned.count('"') + cleaned.count("\u201c") + cleaned.count("\u201d") == 1:
        cleaned = cleaned[1:].strip()
    if cleaned.endswith(("\u201d", '"')) and cleaned.count('"') + cleaned.count("\u201c") + cleaned.count("\u201d") == 1:
        cleaned = cleaned[:-1].strip()
    if cleaned.startswith("\u2018") and cleaned.count("\u2018") + cleaned.count("\u2019") == 1:
        cleaned = cleaned[1:].strip()
    return cleaned


def normalize_chapter_key(ref: str) -> str | None:
    """Normalize a chapter reference like 'Chapter-VII' or 'Chapter IV-B' to 'VII' / 'IV-B'."""
    s = re.sub(r"\s+", " ", ref.strip().translate(_QUOTE_TRANSLATE))
    m = _CHAPTER_PREFIX_RE.match(s) or _CHAPTER_KEY_RE.match(s)
    if not m:
        return None
    key = re.sub(r"\s+", "", m.group(1)).upper()
    return key


def normalize_para_id(ref: str) -> str:
    """Convert compact or prose references into canonical node IDs like '6(1)' or 'chapter:VII'."""
    raw = re.sub(r"\s+", " ", ref.strip().translate(_QUOTE_TRANSLATE)).strip(" .,:;")
    if not raw:
        return ""
    if raw.lower().startswith("chapter"):
        key = normalize_chapter_key(raw)
        return f"chapter:{key}" if key else raw

    m_compact = _COMPACT_PARA_RE.match(raw)
    if m_compact:
        return re.sub(r"\s+", "", m_compact.group(1))
    m_bare = _BARE_ID_RE.match(re.sub(r"\s+", "", raw))
    if m_bare:
        return m_bare.group(1)

    if " of " in raw.lower():
        parts = _SUB_CLAUSE_OF_RE.findall(raw)
        if parts:
            parts_rev = list(reversed(parts))
            head = parts_rev[0]
            tail = "".join(f"({p})" for p in parts_rev[1:])
            return f"{head}{tail}"

    m_single = _SUB_CLAUSE_OF_RE.search(raw)
    if m_single:
        return m_single.group(1)
    return raw


def expand_para_range(start_ref: str, end_ref: str) -> list[str]:
    """Expand numeric ('47'..'51') or alpha-suffixed ('29A'..'29D') paragraph ranges."""
    s_id = normalize_para_id(start_ref)
    e_id = normalize_para_id(end_ref)
    ms, me = _PARA_NUM_SPLIT_RE.match(s_id), _PARA_NUM_SPLIT_RE.match(e_id)
    if ms and me:
        sn, sa = int(ms.group(1)), ms.group(2).upper()
        en, ea = int(me.group(1)), me.group(2).upper()
        if not sa and not ea and 0 <= en - sn <= 200:
            return [str(n) for n in range(sn, en + 1)]
        if sn == en and len(sa) == 1 and len(ea) == 1 and 0 <= ord(ea) - ord(sa) <= 25:
            return [f"{sn}{chr(c)}" for c in range(ord(sa), ord(ea) + 1)]

    ps, pe = _PAREN_RANGE_RE.match(s_id), _PAREN_RANGE_RE.match(e_id)
    if ps and pe and ps.group(1) == pe.group(1):
        sn, sa = int(ps.group(2)), ps.group(3)
        en, ea = int(pe.group(2)), pe.group(3)
        if not sa and not ea and 0 <= en - sn <= 50:
            return [f"{ps.group(1)}({n})" for n in range(sn, en + 1)]
    return []


def parent_para_id(node_id: str) -> str | None:
    """Return immediate parent ID (e.g. '5(2)(i)' -> '5(2)', '5(2)' -> '5', '5' -> None)."""
    if node_id.startswith("chapter:"):
        key = node_id.split(":", 1)[1]
        if "-" in key:
            return f"chapter:{key.split('-', 1)[0]}"
        return None
    if _PARENT_SUFFIX_RE.search(node_id):
        return _PARENT_SUFFIX_RE.sub("", node_id)
    return None


def root_para_id(node_id: str) -> str:
    """Return top-level paragraph ID for any descendant (e.g. '5(2)(i)' -> '5')."""
    if node_id.startswith("chapter:"):
        return node_id
    return node_id.split("(", 1)[0]


_QUOTE_CHAR_CLASS = {"'": r"['\u2018\u2019]", '"': r'["\u201c\u201d]', "-": r"[-–—]"}


def build_fuzzy_pattern(needle: str) -> re.Pattern[str]:
    """Build a regex matching needle across smart quotes, dashes, and whitespace."""
    norm = normalize_for_match(needle)
    parts = [r"\s+" if ch == " " else _QUOTE_CHAR_CLASS.get(ch, re.escape(ch)) for ch in norm]
    pat = "".join(parts)
    if norm and norm[0].isalnum():
        pat = r"(?<!\w)" + pat
    if norm and norm[-1].isalnum():
        pat = pat + r"(?!\w)"
    return re.compile(pat)

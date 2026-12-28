"""OCR-tolerant fuzzy matching strictly against known circular numbers."""

from __future__ import annotations

import re
from collections.abc import Iterable

_CONFUSABLE_MAP = str.maketrans(
    {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "|": "1",
        "S": "5",
        "B": "8",
        "Z": "2",
        "G": "6",
    }
)

_CLEAN_DIGITS_RE = re.compile(r"^\d+$")
_HAS_NON_ALNUM_RE = re.compile(r"[^A-Z0-9/\-_]")


def normalize_circular_text(raw: str) -> str:
    """Remove OCR spacing around separators and uppercase."""
    cleaned = raw.strip().upper()
    cleaned = re.sub(r"\s*([/\-_])\s*", r"\1", cleaned)
    cleaned = re.sub(r"\s+", "", cleaned)
    cleaned = cleaned.rstrip(".,;:)]}")
    cleaned = cleaned.lstrip("([")
    return cleaned


def fold_ocr_confusables(text: str) -> str:
    """Fold common OCR confusable characters (O/0, l/I/1, S/5, B/8) for matching."""
    norm = normalize_circular_text(text)
    norm = norm.replace("-", "/").replace("_", "/")
    return norm.translate(_CONFUSABLE_MAP)


def canonicalize_numeric_segments(raw: str) -> str:
    """Repair OCR digit confusions inside numeric segments like year and serial no."""
    norm = normalize_circular_text(raw)
    parts = norm.split("/")
    if len(parts) >= 4:
        parts[1] = parts[1].translate(_CONFUSABLE_MAP)
        parts[-1] = parts[-1].translate(_CONFUSABLE_MAP)
        return "/".join(parts)
    return norm


def levenshtein(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _has_clean_numeric_conflict(raw_ref: str, cand: str) -> bool:
    """Reject linking two circulars whose clean numeric segments (year/serial) differ."""
    norm_ref = normalize_circular_text(raw_ref).replace("-", "/").replace("_", "/")
    norm_cand = normalize_circular_text(cand).replace("-", "/").replace("_", "/")
    ref_parts = norm_ref.split("/")
    cand_parts = norm_cand.split("/")

    if len(ref_parts) == len(cand_parts) and len(cand_parts) >= 2:
        for r_seg, c_seg in zip(ref_parts, cand_parts):
            c_fold = c_seg.translate(_CONFUSABLE_MAP)
            if not _CLEAN_DIGITS_RE.fullmatch(c_fold):
                continue
            # If the reference segment has non-alnum OCR garbage (e.g. '00)' or '202$'),
            # allow edit-distance matching to resolve it when unambiguous.
            if _HAS_NON_ALNUM_RE.search(r_seg):
                continue
            r_fold = r_seg.translate(_CONFUSABLE_MAP)
            if _CLEAN_DIGITS_RE.fullmatch(r_fold) and r_fold != c_fold:
                return True
        return False

    # Different segment counts (e.g., dropped slash 'MFCA2023/CIR/002'):
    # compare extracted clean digit runs if no non-alnum corruption is present.
    if not _HAS_NON_ALNUM_RE.search(norm_ref):
        ref_nums = re.findall(r"\d+", fold_ocr_confusables(norm_ref))
        cand_nums = re.findall(r"\d+", fold_ocr_confusables(norm_cand))
        if ref_nums and cand_nums and ref_nums != cand_nums:
            return True
    return False


def match_known_circular(
    raw_ref: str,
    known_numbers: Iterable[str],
    max_distance: int = 1,
) -> str | None:
    """Fuzzy-match an OCR-noisy reference strictly against known circular numbers.

    Tolerates whitespace, separator changes, confusable glyphs (0/O, 1/l/I, 5/S, 8/B),
    and single-character OCR errors without linking two genuinely different circulars
    (e.g., different serial numbers or years). Returns None if unresolved or ambiguous.
    """
    known = list(dict.fromkeys(known_numbers))
    if not raw_ref or not known:
        return None

    norm_ref = normalize_circular_text(raw_ref)
    for cand in known:
        if normalize_circular_text(cand) == norm_ref:
            return cand

    folded_ref = fold_ocr_confusables(raw_ref)
    folded_hits = [c for c in known if fold_ocr_confusables(c) == folded_ref]
    if len(folded_hits) == 1:
        return folded_hits[0]
    if len(folded_hits) > 1:
        return None

    scored: list[tuple[int, str]] = []
    for cand in known:
        if _has_clean_numeric_conflict(raw_ref, cand):
            continue
        folded_cand = fold_ocr_confusables(cand)
        dist = levenshtein(folded_ref, folded_cand)
        max_len = max(len(folded_ref), len(folded_cand), 1)
        if dist <= max_distance and (dist / max_len) <= 0.15:
            scored.append((dist, cand))

    if not scored:
        return None
    scored.sort(key=lambda item: item[0])
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]

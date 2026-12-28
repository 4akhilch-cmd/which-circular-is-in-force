"""Reader-independent page quality gate for flagging unreadable pages for review."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

UNREADABLE_ANSWER = "unreadable, send for review"

_LAP_KERNEL = ImageFilter.Kernel(
    size=(3, 3),
    kernel=(0, 1, 0, 1, -4, 1, 0, 1, 0),
    scale=1,
    offset=128,
)

_CLEAN_ALPHA_RE = re.compile(r"^[A-Za-z]+(?:-[A-Za-z]+)*$")
_CLEAN_NUM_OR_REF_RE = re.compile(
    r"^(?:[$€£¥₹]?[\d,]+(?:\.\d+)?%?|(?:\d+[a-z]{1,3})|"
    r"[A-Za-z0-9]+(?:[/\-._+][A-Za-z0-9]+)+)$",
    re.IGNORECASE,
)
_DEVANAGARI_TOK_RE = re.compile(r"^[\u0900-\u097F]+(?:-[\u0900-\u097F]+)*$")
_STRUCTURAL_TOK_RE = re.compile(r"^(?:#+|&|—|–|-+|\|+)$")
_AGREE_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0900-\u097F]+")


@dataclass(frozen=True)
class QualityGateConfig:
    """Thresholds calibrated on seed-42 corpus only (no held-out tuning)."""

    min_width: int = 600
    min_height: int = 800
    min_sharpness: float = 250.0  # Laplacian variance on grayscale page
    min_text_chars: int = 20
    min_tokens: int = 4
    max_garbled_ratio: float = 0.07
    min_reader_agreement: float = 0.65


@dataclass(frozen=True)
class PageQuality:
    """Outcome of the reader-independent readability gate for one page."""

    page_id: str
    readable: bool
    reasons: tuple[str, ...] = ()
    width: int | None = None
    height: int | None = None
    sharpness: float | None = None
    garbled_ratio: float = 0.0
    reader_agreement: float | None = None


def measure_image_quality(
    page_image: str | Path | Image.Image,
) -> tuple[int, int, float]:
    """Return (width, height, laplacian_variance) for a page image."""
    if isinstance(page_image, Image.Image):
        gray = page_image.convert("L")
    else:
        with Image.open(Path(page_image)) as img:
            gray = img.convert("L")
    width, height = gray.size
    lap = gray.filter(_LAP_KERNEL)
    sharpness = float(ImageStat.Stat(lap).var[0])
    return width, height, sharpness


def compute_garbled_token_ratio(text: str) -> float:
    """Estimate fraction of tokens exhibiting OCR corruption or garbled characters."""
    tokens = text.split()
    if not tokens:
        return 1.0
    garbled = 0
    for tok in tokens:
        stripped = tok.strip(".,;:()[]{}|\"'`~*-—–•")
        if not stripped:
            if len(tok) >= 2 and not _STRUCTURAL_TOK_RE.fullmatch(tok):
                garbled += 1
            continue
        if _CLEAN_ALPHA_RE.fullmatch(stripped):
            if len(stripped) >= 4 and re.search(r"[a-z][A-Z]", stripped):
                garbled += 1
            elif len(stripped) >= 6 and not stripped.isupper() and not re.search(r"[aeiouyAEIOUY]", stripped):
                garbled += 1
        elif _CLEAN_NUM_OR_REF_RE.fullmatch(stripped):
            continue
        elif _DEVANAGARI_TOK_RE.fullmatch(stripped):
            continue
        elif _STRUCTURAL_TOK_RE.fullmatch(stripped):
            continue
        else:
            garbled += 1
    return garbled / len(tokens)


def compute_reader_agreement(text_a: str, text_b: str) -> float:
    """Compute token-level Dice agreement between two reads ignoring Markdown syntax."""
    toks_a = _AGREE_TOKEN_RE.findall(text_a.lower())
    toks_b = _AGREE_TOKEN_RE.findall(text_b.lower())
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    ca = Counter(toks_a)
    cb = Counter(toks_b)
    overlap = sum(min(cnt, cb[tok]) for tok, cnt in ca.items())
    return (2.0 * overlap) / (len(toks_a) + len(toks_b))


def assess_page_quality(
    page_id: str,
    text: str,
    image_path: str | Path | Image.Image | None = None,
    secondary_text: str | None = None,
    config: QualityGateConfig | None = None,
    cached_image_stats: tuple[int, int, float] | None = None,
) -> PageQuality:
    """Evaluate image sharpness/resolution plus text sanity and cross-reader agreement."""
    cfg = config or QualityGateConfig()
    reasons: list[str] = []

    width: int | None = None
    height: int | None = None
    sharpness: float | None = None

    if cached_image_stats is not None:
        width, height, sharpness = cached_image_stats
    elif isinstance(image_path, Image.Image):
        width, height, sharpness = measure_image_quality(image_path)
    elif image_path:
        path = Path(image_path)
        if path.exists() and path.is_file():
            width, height, sharpness = measure_image_quality(path)

    if width is not None and height is not None:
        if width < cfg.min_width or height < cfg.min_height:
            reasons.append("low_resolution")
    if sharpness is not None and sharpness < cfg.min_sharpness:
        reasons.append("low_sharpness")

    stripped_text = text.strip()
    tokens = stripped_text.split()
    if len(stripped_text) < cfg.min_text_chars or len(tokens) < cfg.min_tokens:
        reasons.append("empty_text")
        garbled = 1.0
    else:
        garbled = compute_garbled_token_ratio(stripped_text)
        if garbled > cfg.max_garbled_ratio:
            reasons.append("garbled_text")

    agreement: float | None = None
    if secondary_text is not None:
        agreement = compute_reader_agreement(stripped_text, secondary_text)
        if agreement < cfg.min_reader_agreement:
            reasons.append("reader_disagreement")

    return PageQuality(
        page_id=page_id,
        readable=len(reasons) == 0,
        reasons=tuple(reasons),
        width=width,
        height=height,
        sharpness=sharpness,
        garbled_ratio=garbled,
        reader_agreement=agreement,
    )

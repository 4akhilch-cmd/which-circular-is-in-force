"""Deterministic Pillow renderer for synthetic circular page images.

Every rendered page is visibly marked SYNTHETIC with a top warning banner,
diagonal watermark, and footer, and degraded into clean / medium / hard tiers.
"""

from __future__ import annotations

from functools import lru_cache
import random
import re
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

PAGE_WIDTH = 900
PAGE_HEIGHT = 1200


@lru_cache(maxsize=16)
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@lru_cache(maxsize=4)
def _watermark_overlay(size: tuple[int, int]) -> Image.Image:
    overlay = Image.new("RGBA", size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    font = _load_font(96, bold=True)
    draw.text((140, 480), "SYNTHETIC", fill=(210, 40, 40, 45), font=font)
    draw.text((190, 620), "FICTIONAL MFCA", fill=(210, 40, 40, 38), font=font)
    return overlay.rotate(24, expand=False, fillcolor=(255, 255, 255, 0))


def _draw_watermark(img: Image.Image) -> Image.Image:
    """Overlay a diagonal translucent SYNTHETIC watermark across the page."""
    combined = Image.alpha_composite(img.convert("RGBA"), _watermark_overlay(img.size))
    return combined.convert("RGB")


def _draw_table(
    draw: ImageDraw.ImageDraw,
    rows: list[list[str]],
    start_y: int,
    font_header: ImageFont.ImageFont,
    font_cell: ImageFont.ImageFont,
) -> int:
    """Draw a bordered table onto the page and return the new y-coordinate."""
    if not rows:
        return start_y
    margin_x = 56
    table_w = PAGE_WIDTH - 2 * margin_x
    ncols = max(len(r) for r in rows)
    col_w = table_w // max(ncols, 1)
    row_h = 34
    y = start_y

    for r_idx, row in enumerate(rows):
        fill = (232, 238, 246) if r_idx == 0 else (252, 252, 252)
        draw.rectangle([margin_x, y, margin_x + table_w, y + row_h], fill=fill, outline=(90, 100, 115))
        for c_idx in range(ncols):
            x0 = margin_x + c_idx * col_w
            draw.line([(x0, y), (x0, y + row_h)], fill=(90, 100, 115), width=1)
            text = row[c_idx] if c_idx < len(row) else ""
            font = font_header if r_idx == 0 else font_cell
            draw.text((x0 + 8, y + 8), text[:28], fill=(20, 24, 30), font=font)
        y += row_h
    return y + 14


def _apply_degradation(img: Image.Image, tier: str, rng: random.Random) -> Image.Image:
    """Apply deterministic scan-style degradation for medium / hard tiers."""
    if tier == "clean":
        return img
    scale = 0.75 if tier == "medium" else 0.62  # low-resolution scan
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.BILINEAR)

    out = img
    if tier == "medium":
        angle = rng.uniform(-1.4, 1.4)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(244, 243, 238))
        out = out.filter(ImageFilter.GaussianBlur(radius=0.5))
        out = ImageEnhance.Contrast(out).enhance(0.90)
        _sprinkle_speckles(out, rng, count=900, strength=28)
        return out

    # Hard degradation: heavier skew, blur, uneven illumination, and scan speckle
    angle = rng.uniform(-2.8, 2.8)
    out = out.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(232, 229, 220))
    out = out.filter(ImageFilter.GaussianBlur(radius=1.0))
    out = ImageEnhance.Contrast(out).enhance(0.76)
    out = ImageEnhance.Brightness(out).enhance(0.94)
    _sprinkle_speckles(out, rng, count=2600, strength=55)
    return out


def _sprinkle_speckles(img: Image.Image, rng: random.Random, count: int, strength: int) -> None:
    pixels = img.load()
    if pixels is None:
        return
    w, h = img.size
    for _ in range(count):
        x = rng.randrange(w)
        y = rng.randrange(h)
        r, g, b = pixels[x, y]
        delta = rng.randint(-strength, strength)
        pixels[x, y] = (
            max(0, min(255, r + delta)),
            max(0, min(255, g + delta)),
            max(0, min(255, b + delta)),
        )


def _draw_markdown_body(draw: ImageDraw.ImageDraw, markdown_text: str) -> None:
    font_h1 = _load_font(22, bold=True)
    font_h2 = _load_font(18, bold=True)
    font_body = _load_font(16, bold=False)
    font_bold = _load_font(16, bold=True)
    y, margin_x = 66, 56
    lines = markdown_text.splitlines()
    i = 0
    while i < len(lines) and y < PAGE_HEIGHT - 80:
        line = lines[i].strip()
        if not line:
            y, i = y + 12, i + 1
            continue
        if line.startswith("|") and line.endswith("|"):
            table_rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = lines[i].strip()
                if not re.fullmatch(r"\|[\s\-:|]+\|", raw):
                    table_rows.append([c.strip() for c in raw.strip("|").split("|")])
                i += 1
            y = _draw_table(draw, table_rows, y, font_bold, font_body)
            continue
        if line.startswith("# "):
            draw.text((margin_x, y), line[2:].strip(), fill=(18, 42, 78), font=font_h1)
            y += 32
        elif line.startswith("## "):
            draw.text((margin_x, y), line[3:].strip(), fill=(24, 58, 102), font=font_h2)
            y += 28
        else:
            font = font_bold if line.startswith(("Circular No", "Effective Date", "Subject", "Supersession")) else font_body
            for wrapped in textwrap.wrap(line, width=78):
                draw.text((margin_x, y), wrapped, fill=(25, 25, 28), font=font)
                y += 23
        i += 1


def render_page_image(
    markdown_text: str,
    out_path: str | Path,
    tier: str = "clean",
    seed: int = 42,
    page_num: int = 1,
    total_pages: int = 1,
) -> Path:
    """Render Markdown circular text into a watermarked PNG page image."""
    img = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, PAGE_WIDTH, 42], fill=(178, 34, 34))
    draw.text(
        (46, 12),
        "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY",
        fill=(255, 255, 255),
        font=_load_font(15, bold=True),
    )
    _draw_markdown_body(draw, markdown_text)
    margin_x = 56
    draw.line([(margin_x, PAGE_HEIGHT - 54), (PAGE_WIDTH - margin_x, PAGE_HEIGHT - 54)], fill=(180, 185, 195))
    draw.text(
        (margin_x, PAGE_HEIGHT - 40),
        f"SYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page {page_num} of {total_pages}",
        fill=(110, 115, 125),
        font=_load_font(13, bold=False),
    )
    img = _apply_degradation(_draw_watermark(img), tier=tier, rng=random.Random(seed))
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target, format="PNG", compress_level=1)
    return target

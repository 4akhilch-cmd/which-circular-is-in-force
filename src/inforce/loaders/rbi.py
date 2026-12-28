"""Read-only RBI notification & Master Direction HTML loader and page renderer.

Source acknowledgement: RBI notification pages remain the property of the Reserve Bank
of India (www.rbi.org.in). Extracted notification text is reproduced unaltered and
nothing from data/ is committed to the repository.
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from inforce.links.extract import extract_page_signals
from inforce.loaders.rbi_html import RbiBodyParser, decode_html_bytes, extract_base_direction_ids

RBI_ATTRIBUTION = (
    "Source: Reserve Bank of India (www.rbi.org.in). "
    "Notification text reproduced unaltered for research/evaluation."
)

PAGE_WIDTH = 900
PAGE_HEIGHT = 1200
_LINE_HEIGHT = 22
_TOP_Y = 48
_WRAP_WIDTH = 84
_MAX_LINES_PER_PAGE = (PAGE_HEIGHT - 110 - _TOP_Y) // _LINE_HEIGHT


@dataclass(frozen=True)
class RbiNotification:
    """Extracted unaltered RBI notification or Master Direction body and metadata."""

    source_file: str
    circular_no: str | None
    issue_date: str | None
    title: str
    body_text: str
    references: tuple[tuple[str, str], ...]
    attribution: str = RBI_ATTRIBUTION
    base_links: tuple[str, ...] = ()
    blocks: tuple[tuple[str, str], ...] = ()


def extract_rbi_notification(html_path: str | Path) -> RbiNotification:
    """Extract only the document body (unaltered) and detect references and base links."""
    path = Path(html_path)
    raw_html = decode_html_bytes(path.read_bytes())
    parser = RbiBodyParser()
    parser.feed(raw_html)
    body = parser.body_text
    if not body:
        raise ValueError(f"Could not locate RBI notification body in {path}")

    signals = extract_page_signals(body)
    title = parser.header_title or str(signals["title"] or "")
    issue_d = signals["issue_date"]
    base_links = parser.base_links or extract_base_direction_ids(raw_html)
    return RbiNotification(
        source_file=path.name,
        circular_no=signals["circular_no"],
        issue_date=issue_d.isoformat() if issue_d else None,
        title=title,
        body_text=body,
        references=tuple(signals["raw_refs"]),
        base_links=base_links,
        blocks=parser.blocks,
    )


def _wrap_text_lines(text: str, width: int = _WRAP_WIDTH) -> list[str]:
    wrapped: list[str] = []
    for para in text.splitlines():
        if not para.strip():
            wrapped.append("")
        else:
            wrapped.extend(textwrap.wrap(para, width=width) or [""])
    return wrapped


def paginate_text(text: str, width: int = _WRAP_WIDTH) -> list[list[str]]:
    """Split text into wrapped page line lists matching render_document_pages."""
    wrapped = _wrap_text_lines(text, width=width)
    step = _MAX_LINES_PER_PAGE
    return [wrapped[i : i + step] for i in range(0, max(len(wrapped), 1), step)]


def block_page_numbers(blocks: list[str], width: int = _WRAP_WIDTH) -> list[int]:
    """Return 1-indexed rendered page number for the start of each body block."""
    pages: list[int] = []
    line_idx = 0
    for idx, block in enumerate(blocks):
        if idx > 0:
            line_idx += 1  # blank separator line from "\n\n".join(blocks)
        pages.append((line_idx // _MAX_LINES_PER_PAGE) + 1)
        line_idx += max(len(_wrap_text_lines(block, width=width)), 1)
    return pages


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_document_pages(
    text: str,
    out_dir: str | Path,
    doc_id: str,
    attribution: str = "",
) -> list[Path]:
    """Render arbitrary unaltered document text cleanly into paginated PNG images."""
    font_body = _load_font(15, bold=False)
    font_footer = _load_font(12, bold=False)
    pages_lines = paginate_text(text)

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    total = len(pages_lines)

    for idx, page_lines in enumerate(pages_lines, start=1):
        img = Image.new("RGB", (PAGE_WIDTH, PAGE_HEIGHT), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        y = _TOP_Y
        for line in page_lines:
            if line:
                draw.text((52, y), line, fill=(20, 20, 24), font=font_body)
            y += _LINE_HEIGHT
        draw.line([(52, PAGE_HEIGHT - 56), (PAGE_WIDTH - 52, PAGE_HEIGHT - 56)], fill=(190, 195, 205))
        footer = f"{attribution} | Page {idx}/{total}" if attribution else f"{doc_id} | Page {idx}/{total}"
        draw.text((52, PAGE_HEIGHT - 42), footer[:115], fill=(95, 100, 110), font=font_footer)
        out_path = target_dir / f"{doc_id}_p{idx:02d}.png"
        img.save(out_path, format="PNG", compress_level=1)
        saved.append(out_path)
    return saved


def load_rbi_folder(
    html_dir: str | Path,
    render_dir: str | Path | None = None,
    pattern: str = "rbi_*.html",
) -> list[dict[str, Any]]:
    """Load RBI HTML notifications read-only, optionally render PNG pages, and report refs."""
    root = Path(html_dir)
    reports: list[dict[str, Any]] = []
    for path in sorted(root.glob(pattern)):
        notif = extract_rbi_notification(path)
        rendered: list[str] = []
        if render_dir is not None:
            imgs = render_document_pages(
                notif.body_text,
                out_dir=Path(render_dir) / path.stem,
                doc_id=path.stem,
                attribution=notif.attribution,
            )
            rendered = [str(p) for p in imgs]
        reports.append(
            {
                "file": notif.source_file,
                "circular_no": notif.circular_no,
                "issue_date": notif.issue_date,
                "title": notif.title,
                "chars": len(notif.body_text),
                "pages_rendered": len(rendered),
                "image_paths": rendered,
                "references": [{"relation": r, "target": t} for r, t in notif.references],
                "base_links": list(notif.base_links),
                "attribution": notif.attribution,
            }
        )
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load RBI HTML notifications and report links.")
    parser.add_argument("html_dir", type=Path, help="Folder containing rbi_*.html pages (read-only).")
    parser.add_argument("--render-dir", type=Path, default=None, help="Optional output dir for PNG pages.")
    args = parser.parse_args(argv)
    reports = load_rbi_folder(args.html_dir, render_dir=args.render_dir)
    print(RBI_ATTRIBUTION)
    for rep in reports:
        refs = ", ".join(f"{r['relation']} -> {r['target']}" for r in rep["references"]) or "(none)"
        print(
            f"{rep['file']} | {rep['circular_no']} | {rep['issue_date']} | "
            f"pages={rep['pages_rendered']} | refs: {refs}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

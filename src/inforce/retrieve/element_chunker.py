"""Fixed-size and element-aware chunkers (tables carry title and column headers)."""

from __future__ import annotations

import re

from inforce.models import Chunk
from inforce.retrieve.chunkers import (
    Chunker,
    HeadingParagraphChunker,
    PageInput,
    _context_prefix,
    _HEADING_RE,
    _is_table_line,
)

_CAPTION_RE = re.compile(r"^(?:Table|Schedule|Annexure|Exhibit)\s+[\w.\-]+[:\-\s].*", re.I)
_SEP_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-+:?\s*\|?\s*$")
_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)
_HTML_ROW_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr>", re.I | re.S)
_HTML_CELL_RE = re.compile(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")


def _split_fixed_windows(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    """Split text into overlapping character windows aligned to whitespace."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]
    step = max(1, chunk_chars - overlap_chars)
    windows: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_chars)
        if end < len(cleaned):
            cut = cleaned.rfind(" ", start + step // 2, end)
            if cut > start:
                end = cut
        piece = cleaned[start:end].strip()
        if piece:
            windows.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap_chars)
    return windows


class FixedSizeChunker(Chunker):
    """Fixed-size sliding-window chunker with character overlap."""

    name = "fixed"

    def __init__(self, chunk_chars: int = 600, overlap_chars: int = 100) -> None:
        if chunk_chars <= 0:
            raise ValueError("chunk_chars must be positive")
        self.chunk_chars = chunk_chars
        self.overlap_chars = min(max(0, overlap_chars), chunk_chars - 1)

    def chunk(self, pages: list[PageInput]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            windows = _split_fixed_windows(page.text, self.chunk_chars, self.overlap_chars)
            for idx, win in enumerate(windows):
                chunks.append(
                    Chunk(
                        chunk_id=f"{page.page_id}::fix{idx}",
                        circular_no=page.circular_no,
                        page_id=page.page_id,
                        page_num=page.page_num,
                        text=win,
                        chunk_type="fixed",
                        heading=page.title,
                        image_path=page.image_path,
                    )
                )
        return chunks


def _html_table_to_markdown(html_table: str) -> str:
    """Convert a simple HTML table block into Markdown pipe rows."""
    rows: list[list[str]] = []
    for raw_row in _HTML_ROW_RE.findall(html_table):
        cells = [_TAG_RE.sub("", c).strip().replace("\n", " ") for c in _HTML_CELL_RE.findall(raw_row)]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines.extend("| " + " | ".join(r) + " |" for r in norm[1:])
    return "\n".join(lines)


def _normalize_html_tables(text: str) -> str:
    """Replace inline HTML tables with Markdown pipe tables for unified parsing."""
    if "<table" not in text.lower():
        return text
    return _HTML_TABLE_RE.sub(lambda m: "\n" + _html_table_to_markdown(m.group(0)) + "\n", text)


def _split_table_headers_and_rows(lines: list[str]) -> tuple[list[str], list[str], str]:
    """Return (header_lines, body_lines, header_summary) for a parsed table."""
    if len(lines) >= 2 and _SEP_ROW_RE.match(lines[1]):
        header_lines = lines[:2]
        body_lines = lines[2:]
    else:
        header_lines = lines[:1]
        body_lines = lines[1:]
    raw_hdr = header_lines[0].strip().strip("|")
    cols = [c.strip() for c in (raw_hdr.split("|") if "|" in raw_hdr else re.split(r"\s{2,}", raw_hdr)) if c.strip()]
    return header_lines, body_lines, ", ".join(cols)


def _consume_table(lines: list[str], start: int) -> tuple[list[str], int]:
    t_lines: list[str] = []
    i = start
    while i < len(lines) and _is_table_line(lines[i]):
        t_lines.append(lines[i].strip())
        i += 1
    return t_lines, i


def _extract_elements(page: PageInput) -> list[tuple[str, str, str]]:
    """Split a page into ('table'|'prose', heading_or_caption, text) elements."""
    lines = _normalize_html_tables(page.text).splitlines()
    elements: list[tuple[str, str, str]] = []
    heading, caption = page.title, ""
    prose_buf: list[str] = []

    def flush_prose() -> None:
        if prose_buf:
            body = "\n".join(prose_buf).strip()
            if body:
                elements.append(("prose", heading, body))
            prose_buf.clear()

    i = 0
    while i < len(lines):
        if _is_table_line(lines[i]):
            t_lines, i = _consume_table(lines, i)
            if len(t_lines) >= 2:
                flush_prose()
                elements.append(("table", caption or heading, "\n".join(t_lines)))
                caption = ""
            else:
                prose_buf.extend(t_lines)
            continue
        stripped = lines[i].strip()
        if _HEADING_RE.match(stripped):
            flush_prose()
            heading, caption = stripped.lstrip("#").strip(), ""
        elif _CAPTION_RE.match(stripped):
            caption = stripped
        prose_buf.append(lines[i])
        i += 1
    flush_prose()
    return elements


class ElementAwareChunker(Chunker):
    """Element-aware chunker where every table chunk carries its title and column headers."""

    name = "element"

    def __init__(self, max_prose_chars: int = 550, max_table_rows: int = 15) -> None:
        self._prose_chunker = HeadingParagraphChunker(max_chars=max_prose_chars)
        self.max_table_rows = max(1, max_table_rows)

    def _table_chunks(
        self, page: PageInput, title: str, table_text: str, start_idx: int
    ) -> list[Chunk]:
        lines = [ln for ln in table_text.splitlines() if ln.strip()]
        header_lines, body_lines, col_summary = _split_table_headers_and_rows(lines)
        prefix = _context_prefix(page, title)
        hdr_banner = f"{prefix}\nTable Title: {title or page.title or page.circular_no}"
        if col_summary:
            hdr_banner += f"\nTable Headers: {col_summary}"
        groups = [
            body_lines[j : j + self.max_table_rows]
            for j in range(0, max(1, len(body_lines)), self.max_table_rows)
        ]
        out: list[Chunk] = []
        for offset, row_group in enumerate(groups):
            body = "\n".join(header_lines + row_group)
            out.append(
                Chunk(
                    chunk_id=f"{page.page_id}::etbl{start_idx + offset}",
                    circular_no=page.circular_no,
                    page_id=page.page_id,
                    page_num=page.page_num,
                    text=f"{hdr_banner}\n{body}",
                    chunk_type="table",
                    heading=title or page.title,
                    image_path=page.image_path,
                )
            )
        return out

    def chunk(self, pages: list[PageInput]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            idx = 0
            for kind, title, body in _extract_elements(page):
                if kind == "table":
                    tbls = self._table_chunks(page, title, body, idx)
                    chunks.extend(tbls)
                    idx += len(tbls)
                else:
                    sub = PageInput(
                        page.circular_no, page.page_id, page.page_num, body, page.image_path, title
                    )
                    for c in self._prose_chunker.chunk([sub]):
                        chunks.append(
                            Chunk(
                                f"{page.page_id}::eseg{idx}",
                                c.circular_no,
                                c.page_id,
                                c.page_num,
                                c.text,
                                c.chunk_type,
                                c.heading,
                                c.image_path,
                            )
                        )
                        idx += 1
        return chunks

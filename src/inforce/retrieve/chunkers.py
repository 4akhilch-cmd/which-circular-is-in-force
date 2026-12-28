"""Chunkers: whole-page, heading/paragraph, table-aware, fixed, and element-aware."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass

from inforce.models import Chunk

_HEADING_RE = re.compile(r"^(?:#{1,4}\s+.+|\d+(?:\.\d+)?\.\s+[A-Z][^\n]{3,80}|Subject\s*:.*)$")
_PIPE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
_MULTI_SPACE_SPLIT = re.compile(r"\s{2,}")


@dataclass(frozen=True)
class PageInput:
    """Normalized page representation passed into chunkers."""

    circular_no: str
    page_id: str
    page_num: int
    text: str
    image_path: str = ""
    title: str = ""


class Chunker(ABC):
    """Interface for splitting document pages into retrievable chunks."""

    name: str = "base"

    @abstractmethod
    def chunk(self, pages: list[PageInput]) -> list[Chunk]:
        """Split page inputs into Chunks."""


class WholePageChunker(Chunker):
    """One chunk per page."""

    name = "page"

    def chunk(self, pages: list[PageInput]) -> list[Chunk]:
        return [
            Chunk(
                chunk_id=f"{p.page_id}::p0",
                circular_no=p.circular_no,
                page_id=p.page_id,
                page_num=p.page_num,
                text=p.text.strip(),
                chunk_type="page",
                heading=p.title,
                image_path=p.image_path,
            )
            for p in pages
            if p.text.strip()
        ]


def _split_paragraphs_with_headings(text: str, default_heading: str) -> list[tuple[str, str]]:
    """Split prose into (heading, block_text) tuples preserving section context."""
    blocks: list[tuple[str, str]] = []
    heading = default_heading
    buf: list[str] = []

    def flush() -> None:
        if buf:
            body = "\n".join(buf).strip()
            if body:
                blocks.append((heading, body))
            buf.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if _HEADING_RE.match(stripped):
            flush()
            heading = stripped.lstrip("#").strip()
            buf.append(stripped)
        else:
            buf.append(stripped)
    flush()
    return blocks


def _context_prefix(page: PageInput, heading: str) -> str:
    parts = [page.circular_no]
    if page.title:
        parts.append(page.title)
    if heading and heading != page.title:
        parts.append(heading)
    return " | ".join(parts)


class HeadingParagraphChunker(Chunker):
    """Splits pages by headings and blank-line paragraphs with heading context."""

    name = "paragraph"

    def __init__(self, max_chars: int = 550) -> None:
        self.max_chars = max_chars

    def chunk(self, pages: list[PageInput]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            idx = 0
            for heading, body in _split_paragraphs_with_headings(page.text, page.title):
                for segment in self._wrap_block(body):
                    prefix = _context_prefix(page, heading)
                    chunks.append(
                        Chunk(
                            f"{page.page_id}::para{idx}",
                            page.circular_no,
                            page.page_id,
                            page.page_num,
                            f"{prefix}\n{segment}",
                            "paragraph",
                            heading,
                            page.image_path,
                        )
                    )
                    idx += 1
        return chunks

    def _wrap_block(self, body: str) -> list[str]:
        if len(body) <= self.max_chars:
            return [body]
        out: list[str] = []
        current = ""
        for sent in re.split(r"(?<=[.!?])\s+", body):
            if current and len(current) + len(sent) + 1 > self.max_chars:
                out.append(current)
                current = sent
            else:
                current = f"{current} {sent}".strip()
        if current:
            out.append(current)
        return out


def _is_table_line(line: str) -> bool:
    """Detect Markdown pipe rows or structurally aligned multi-column rows."""
    stripped = line.strip()
    if not stripped:
        return False
    if _PIPE_ROW_RE.match(stripped):
        return True
    cols = [c for c in _MULTI_SPACE_SPLIT.split(stripped) if c]
    if len(cols) >= 3 and all(len(c) <= 45 for c in cols):
        return True
    return len(cols) == 2 and all(len(c) <= 45 for c in cols) and bool(re.search(r"\d", cols[1]))


def _segment_table_and_prose(page: PageInput) -> list[tuple[str, str, str]]:
    """Split page text into ('table'|'prose', heading, segment_text) tuples."""
    lines = page.text.splitlines()
    segments: list[tuple[str, str, str]] = []
    heading = page.title
    prose_buf: list[str] = []
    i = 0

    def flush_prose() -> None:
        if prose_buf:
            prose_text = "\n".join(prose_buf).strip()
            if prose_text:
                segments.append(("prose", heading, prose_text))
            prose_buf.clear()

    while i < len(lines):
        if _is_table_line(lines[i]):
            t_lines: list[str] = []
            while i < len(lines) and _is_table_line(lines[i]):
                t_lines.append(lines[i].strip())
                i += 1
            if len(t_lines) >= 2:
                flush_prose()
                segments.append(("table", heading, "\n".join(t_lines)))
            else:
                prose_buf.extend(t_lines)
            continue
        stripped = lines[i].strip()
        if _HEADING_RE.match(stripped):
            flush_prose()
            heading = stripped.lstrip("#").strip()
        prose_buf.append(lines[i])
        i += 1
    flush_prose()
    return segments


class TableAwareChunker(Chunker):
    """Keeps Markdown or aligned tables intact as dedicated chunks alongside prose."""

    name = "table"

    def __init__(self, max_prose_chars: int = 550) -> None:
        self._prose_chunker = HeadingParagraphChunker(max_chars=max_prose_chars)

    def chunk(self, pages: list[PageInput]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            chunks.extend(self._chunk_page(page))
        return chunks

    def _chunk_page(self, page: PageInput) -> list[Chunk]:
        out: list[Chunk] = []
        idx = 0
        for kind, seg_heading, seg_text in _segment_table_and_prose(page):
            if kind == "table":
                prefix = _context_prefix(page, seg_heading)
                out.append(Chunk(f"{page.page_id}::tbl{idx}", page.circular_no, page.page_id, page.page_num, f"{prefix}\n{seg_text}", "table", seg_heading, page.image_path))
                idx += 1
                continue
            sub = PageInput(page.circular_no, page.page_id, page.page_num, seg_text, page.image_path, seg_heading or page.title)
            for c in self._prose_chunker.chunk([sub]):
                out.append(Chunk(f"{page.page_id}::seg{idx}", c.circular_no, c.page_id, c.page_num, c.text, c.chunk_type, c.heading, c.image_path))
                idx += 1
        return out


def get_chunker(name: str) -> Chunker:
    """Instantiate a chunker by name ('fixed', 'page', 'paragraph', 'table', 'element')."""
    from inforce.retrieve.element_chunker import ElementAwareChunker, FixedSizeChunker

    registry: dict[str, type[Chunker]] = {
        "fixed": FixedSizeChunker,
        "page": WholePageChunker,
        "paragraph": HeadingParagraphChunker,
        "table": TableAwareChunker,
        "element": ElementAwareChunker,
        "element_aware": ElementAwareChunker,
    }
    if name not in registry:
        raise ValueError(f"Unknown chunker '{name}'. Choose from: {', '.join(sorted(registry))}")
    return registry[name]()

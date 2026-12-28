"""Bridge between visual page Readers (Patram / cache) and the clause/amendment parsers."""

from __future__ import annotations

import re
import tempfile
from datetime import date
from pathlib import Path

from inforce.clauses.amendment_parser import parse_amendment_blocks
from inforce.clauses.base_parser import parse_base_blocks
from inforce.clauses.models import AmendmentDoc, DocumentTree
from inforce.links.extract import extract_page_signals
from inforce.loaders.rbi import extract_rbi_notification, render_document_pages
from inforce.readers.base import Reader
from inforce.readers.cached import CachedReader

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
_FENCE_OPEN_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n")
_FENCE_CLOSE_RE = re.compile(r"\n\s*```\s*$")
_FOOTER_RE = re.compile(
    r"^(?:Source:\s*Reserve Bank of India\b.*|\S.+?)\s*\|\s*Page\s+\d+\s*(?:/|of)\s*\d+\s*$",
    re.IGNORECASE,
)
_HR_RE = re.compile(r"^\s*[-*_]{3,}\s*$")
_HEADING_RE = re.compile(r"^#{1,6}\s+")
_BLOCKQUOTE_RE = re.compile(r"^>\s*")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")
_MD_ESCAPE_RE = re.compile(r"\\([()\[\].\-_*])")
_BLOCK_START_RE = re.compile(
    r'^(?:["\u201c\u2018\']\s*)?(?:'
    r"Chapter[\s:\-\u2013\u2014]+[IVXLCDM]+|"
    r"[A-Z]\d?\.\s+|"
    r"\d+[A-Za-z]?\.\s+|"
    r"\(\d+[a-z]?\)\s+|"
    r"\([a-z]{1,4}\)\s+|"
    r"Provided\s+(?:further\s+)?that\b|"
    r"\([A-Z][A-Za-z.\s]+\)\s*$"
    r")",
    re.IGNORECASE,
)
_PAYLOAD_LEAD_END_RE = re.compile(r"(?:namely\s*[:,\-\u2013\u2014]*|:\s*[\-\u2013\u2014])\s*$", re.IGNORECASE)


def markdown_to_clause_text(markdown_text: str) -> str:
    """Rebuild clean clause-parser text from Patram Markdown (or plain OCR) page output."""
    text = markdown_text.strip()
    if text.startswith("```"):
        text = _FENCE_OPEN_RE.sub("", text, count=1)
        text = _FENCE_CLOSE_RE.sub("", text, count=1)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if _FOOTER_RE.match(line) or _HR_RE.match(line):
            continue
        line = _BLOCKQUOTE_RE.sub("", line)
        line = _HEADING_RE.sub("", line)
        line = _BOLD_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), line)
        line = _ITALIC_RE.sub(r"\1", line)
        line = _MD_ESCAPE_RE.sub(r"\1", line)
        cleaned_lines.append(line.strip())

    rebuilt = "\n".join(cleaned_lines)
    return re.sub(r"\n{3,}", "\n\n", rebuilt).strip()


def pages_to_clause_blocks(pages: list[tuple[int, str]]) -> list[tuple[str, str, int]]:
    """Rebuild ordered (css_class, block_text, page_num) blocks from read pages.

    Joins visually wrapped lines inside paragraphs (including across page breaks when
    a sentence continues) while keeping numbered clauses, chapters, provisos, and
    quoted amendment payloads as distinct blocks.
    """
    blocks: list[tuple[str, str, int]] = []
    buf: list[str] = []
    buf_page = 1

    def _flush() -> None:
        if buf:
            blocks.append(("", " ".join(buf), buf_page))
            buf.clear()

    for page_num, page_text in pages:
        cleaned = markdown_to_clause_text(page_text)
        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                _flush()
                continue
            if _BLOCK_START_RE.match(line):
                _flush()
                buf.append(line)
                buf_page = page_num
            else:
                if not buf:
                    buf_page = page_num
                buf.append(line)
            if _PAYLOAD_LEAD_END_RE.search(line):
                _flush()
        if buf and buf[-1].endswith((".", ":", ";", "!", "?", '"', "\u201d", ")")):
            _flush()
    _flush()
    return blocks


def reader_display_name(reader: Reader) -> str:
    """Return a clear, user-facing label naming the reader that produced the text."""
    if isinstance(reader, CachedReader):
        return f"cache ({reader.name})"
    return reader.name


def render_clause_document_pages(
    doc_path: str | Path,
    out_dir: str | Path,
    doc_id: str | None = None,
) -> tuple[list[Path], str]:
    """Render an RBI HTML document to PNG pages, or collect pre-rendered page images."""
    path = Path(doc_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if path.is_dir():
        images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
        if not images:
            raise ValueError(f"No page images found in directory: {path}")
        return images, path.name

    if path.suffix.lower() in _IMAGE_EXTS:
        return [path], path.name

    if path.suffix.lower() in {".html", ".htm"}:
        notif = extract_rbi_notification(path)
        stem = doc_id or path.stem
        rendered = render_document_pages(
            notif.body_text,
            out_dir=Path(out_dir) / stem,
            doc_id=stem,
            attribution=notif.attribution,
        )
        return rendered, path.name

    raise ValueError(
        f"Unsupported clause document '{path}'. Pass an RBI HTML file, a page image, or a folder of page images."
    )


def read_clause_document(
    doc_path: str | Path,
    reader: Reader,
    *,
    render_dir: str | Path | None = None,
) -> tuple[list[tuple[int, str]], str, str]:
    """Render a document to page images and read every page with `reader` (never falls back to HTML)."""
    label = reader_display_name(reader)
    if render_dir is not None:
        img_paths, source_file = render_clause_document_pages(doc_path, out_dir=render_dir)
        pages = [
            (idx, markdown_to_clause_text(reader.read(img_path, page_id=img_path.stem).text))
            for idx, img_path in enumerate(img_paths, start=1)
        ]
        return pages, source_file, label

    with tempfile.TemporaryDirectory(prefix="inforce_clause_") as tmp_dir:
        img_paths, source_file = render_clause_document_pages(doc_path, out_dir=tmp_dir)
        pages = [
            (idx, markdown_to_clause_text(reader.read(img_path, page_id=img_path.stem).text))
            for idx, img_path in enumerate(img_paths, start=1)
        ]
        return pages, source_file, label


def _extract_reader_metadata(pages: list[tuple[int, str]]) -> tuple[str, str | None, date | None]:
    sample = "\n\n".join(text for _, text in pages[:2])
    signals = extract_page_signals(sample)
    title = str(signals["title"] or "")
    circular_no = signals["circular_no"]
    issue_d = signals["issue_date"]
    return title, circular_no, issue_d


def parse_base_with_reader(
    doc_path: str | Path,
    reader: Reader,
    *,
    render_dir: str | Path | None = None,
) -> tuple[DocumentTree, str]:
    """Render base document to pages, read with `reader`, rebuild text, and parse DocumentTree."""
    pages, source_file, label = read_clause_document(doc_path, reader, render_dir=render_dir)
    title, circular_no, issue_d = _extract_reader_metadata(pages)
    blocks = pages_to_clause_blocks(pages)
    tree = parse_base_blocks(
        blocks,
        source_file=source_file,
        title=title,
        circular_no=circular_no,
        issue_date=issue_d,
        skip_preamble=True,
    )
    return tree, label


def parse_amendment_with_reader(
    doc_path: str | Path,
    reader: Reader,
    *,
    render_dir: str | Path | None = None,
) -> tuple[AmendmentDoc, str]:
    """Render amendment document to pages, read with `reader`, rebuild text, and parse AmendmentDoc."""
    pages, source_file, label = read_clause_document(doc_path, reader, render_dir=render_dir)
    _, circular_no, issue_d = _extract_reader_metadata(pages)
    blocks = pages_to_clause_blocks(pages)
    amend = parse_amendment_blocks(
        blocks,
        source_file=source_file,
        circular_no=circular_no,
        issue_date=issue_d,
        base_id=None,
    )
    return amend, label

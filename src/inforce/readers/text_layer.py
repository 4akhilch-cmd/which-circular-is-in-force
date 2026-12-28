"""PDF embedded text-layer reader with lazy pypdf import."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inforce.models import PageText
from inforce.readers.base import PageImageInput, Reader, resolve_page_id


def _parse_pdf_spec(source: str | Path, page_index: int | None) -> tuple[Path, int]:
    """Resolve 'doc.pdf#page=2' or explicit 0-based page_index."""
    raw = str(source)
    if "#page=" in raw:
        path_part, page_part = raw.rsplit("#page=", 1)
        idx = max(int(page_part) - 1, 0)
        return Path(path_part), idx
    return Path(raw), 0 if page_index is None else int(page_index)


class TextLayerReader(Reader):
    """Extracts embedded text directly from PDF pages without OCR."""

    def __init__(self) -> None:
        self.name = "text_layer"
        self.mode = "text"

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        pdf_source = kwargs.get("pdf_path", page_image)
        if not isinstance(pdf_source, (str, Path)):
            raise TypeError(
                "TextLayerReader expects a PDF path (str/Path) or pdf_path kwarg."
            )

        pdf_path, page_idx = _parse_pdf_spec(pdf_source, kwargs.get("page_index"))
        page_id = resolve_page_id(
            page_image if isinstance(page_image, (str, Path)) else pdf_path,
            kwargs.get("page_id"),
        )
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "TextLayerReader requires pypdf: pip install -e .[pdf]"
            ) from exc

        reader = PdfReader(str(pdf_path))
        if page_idx < 0 or page_idx >= len(reader.pages):
            raise IndexError(
                f"Page index {page_idx} out of range for {pdf_path} ({len(reader.pages)} pages)"
            )
        text = (reader.pages[page_idx].extract_text() or "").strip()
        return PageText(
            page_id=page_id,
            text=text,
            reader_name=self.name,
            mode=self.mode,
            metadata={"pdf_path": str(pdf_path), "page_index": page_idx},
        )

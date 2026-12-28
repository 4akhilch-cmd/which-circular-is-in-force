"""Optional Docling page reader (strong second reader, cached per page)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from inforce.models import PageText
from inforce.readers.base import (
    ModelLoadError,
    PageImageInput,
    Reader,
    resolve_page_id,
)


def _export_docling_markdown(conversion_result: Any) -> str:
    """Extract Markdown text from a Docling conversion result."""
    doc = getattr(conversion_result, "document", conversion_result)
    if hasattr(doc, "export_to_markdown"):
        return str(doc.export_to_markdown()).strip()
    return str(doc).strip()


class DoclingReader(Reader):
    """Reads page images via Docling DocumentConverter with lazy optional import."""

    name = "docling"
    mode = "markdown"

    def __init__(self, converter: Any | None = None) -> None:
        self._converter: Any | None = converter
        self._load_error: ModelLoadError | None = None

    def _ensure_loaded(self) -> Any:
        if self._converter is not None:
            return self._converter
        if self._load_error is not None:
            raise self._load_error
        try:
            from docling.document_converter import (  # type: ignore[import-not-found]
                DocumentConverter,
            )
        except ImportError as exc:
            err = ModelLoadError(
                "DoclingReader requires optional dependency: pip install -e .[docling]"
            )
            self._load_error = err
            raise err from exc
        try:
            self._converter = DocumentConverter()
        except Exception as exc:  # noqa: BLE001
            err = ModelLoadError(f"Failed to initialize Docling DocumentConverter: {exc}")
            self._load_error = err
            raise err from exc
        return self._converter

    def load(self) -> None:
        """Eagerly initialize Docling, raising ModelLoadError if unavailable."""
        self._ensure_loaded()

    def _convert_path(self, converter: Any, path: Path) -> str:
        if not path.exists():
            raise FileNotFoundError(f"Page image not found: {path}")
        return _export_docling_markdown(converter.convert(str(path)))

    def _convert_pil(self, converter: Any, image: Image.Image) -> str:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "page.png"
            image.convert("RGB").save(tmp_path)
            return _export_docling_markdown(converter.convert(str(tmp_path)))

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        converter = self._ensure_loaded()
        page_id = resolve_page_id(page_image, kwargs.get("page_id"))
        if isinstance(page_image, Image.Image):
            text = self._convert_pil(converter, page_image)
        else:
            text = self._convert_path(converter, Path(page_image))
        return PageText(
            page_id=page_id,
            text=text,
            reader_name=self.name,
            mode=self.mode,
            metadata={"backend": "docling", "export": "markdown"},
        )

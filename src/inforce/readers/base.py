"""Document page reader interface and helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from PIL import Image

from inforce.models import PageText

PageImageInput = str | Path | Image.Image


class ModelLoadError(RuntimeError):
    """Fatal error raised when a reader's model/backend cannot be loaded."""


def resolve_page_id(page_image: PageImageInput, page_id: str | None = None) -> str:
    """Derive a stable page identifier from an image path or explicit ID."""
    if page_id:
        return page_id
    if isinstance(page_image, (str, Path)):
        return Path(page_image).stem
    return "in_memory_page"


def load_pil_image(page_image: PageImageInput) -> Image.Image:
    """Open an image path or return a copy of an in-memory PIL Image in RGB mode."""
    if isinstance(page_image, Image.Image):
        return page_image.convert("RGB")
    path = Path(page_image)
    if not path.exists():
        raise FileNotFoundError(f"Page image not found: {path}")
    with Image.open(path) as img:
        return img.convert("RGB")


class Reader(ABC):
    """Unified interface for turning a page image into structured text."""

    name: str = "base"
    mode: str = "ocr"

    @abstractmethod
    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        """Read a single page image and return a PageText instance."""

"""Clearly labelled SIMULATED/FAKE readers for CPU demo cache and unit tests.

WARNING: Outputs produced here are deterministic synthetic simulations of reader
characteristics (e.g., markdown preservation vs flattened OCR tables and scan noise).
They are NEVER real Patram or Tesseract GPU/OCR reads and must never be reported as
real benchmark scores.
"""

from __future__ import annotations

import random
import re
from typing import Any

from inforce.models import PageText
from inforce.readers.base import PageImageInput, Reader, resolve_page_id
from inforce.readers.cached import CacheStore

_CONFUSABLES = str.maketrans({"0": "O", "1": "l", "5": "S"})


def _flatten_markdown_tables(text: str) -> str:
    """Simulate plain OCR losing Markdown pipe table structure."""
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if re.fullmatch(r"\|[\s\-:|]+\|", stripped):
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            lines.append("  ".join(cells))
        else:
            lines.append(line)
    return "\n".join(lines)


def _inject_ocr_noise(
    text: str,
    rng: random.Random,
    char_noise_rate: float,
    space_in_ref: bool = False,
) -> str:
    """Simulate realistic scan/OCR character confusions on degraded pages."""
    out = text
    if space_in_ref:
        out = re.sub(
            r"\b(MFCA)/(\d{4})/([A-Z]+)/(\d{3})\b",
            r"\1 / \2 / \3 / \4",
            out,
        )
    if char_noise_rate <= 0.0:
        return out

    noisy_lines: list[str] = []
    for line in out.splitlines():
        if rng.random() < char_noise_rate:
            # Introduce realistic 0->O / 1->l confusions in circular numbers or prose
            line = re.sub(
                r"(MFCA\s*/\s*\d{4}\s*/\s*[A-Z]+\s*/\s*)(\d{3})",
                lambda m: m.group(1) + m.group(2).translate(_CONFUSABLES),
                line,
            )
        if rng.random() < char_noise_rate * 0.5 and len(line) > 25:
            # Drop one non-space character occasionally on hard scans
            idx = rng.randint(5, len(line) - 5)
            if line[idx].isalpha():
                line = line[:idx] + line[idx + 1 :]
        noisy_lines.append(line)
    return "\n".join(noisy_lines)


def _garble_hard_table_values(text: str, rng: random.Random, rate: float) -> str:
    """Simulate plain OCR misreading numeric table cells on heavily degraded scans."""
    if rate <= 0.0:
        return text
    lines: list[str] = []
    for line in text.splitlines():
        if re.search(r"^\s*Tier\b|^\s*Slab\b|^\s*Band\b", line) and rng.random() < rate:
            line = line.replace("%", " ").replace("INR", "lNR")
        lines.append(line)
    return "\n".join(lines)


class FakeReader(Reader):
    """Clearly labelled in-memory fake reader for unit tests."""

    def __init__(self, page_map: dict[str, str], name: str = "fake_test_reader") -> None:
        self._page_map = dict(page_map)
        self.name = name
        self.mode = "fake"

    def read(self, page_image: PageImageInput, **kwargs: Any) -> PageText:
        page_id = resolve_page_id(page_image, kwargs.get("page_id"))
        if page_id not in self._page_map:
            raise KeyError(f"FakeReader has no entry for '{page_id}'")
        return PageText(
            page_id=page_id,
            text=self._page_map[page_id],
            reader_name=self.name,
            mode=self.mode,
            metadata={"simulated": True},
        )


def build_simulated_demo_cache(
    pages: list[dict[str, Any]],
    seed: int = 42,
) -> CacheStore:
    """Build a clearly labelled simulated cache for CPU `--demo-cache` testing."""
    rng = random.Random(seed + 9001)
    store = CacheStore(
        meta={
            "simulated": True,
            "warning": (
                "SIMULATED DEMO CACHE ONLY (not real Patram/Tesseract GPU reads). "
                "Use scripts/record_gpu.py for real benchmark results."
            ),
            "seed": seed,
        }
    )

    noise_by_tier = {"clean": 0.0, "medium": 0.18, "hard": 0.45}
    for page in pages:
        page_id = page["page_id"]
        markdown = page["markdown"]
        tier = page.get("degradation_tier", "clean")
        tier_noise = noise_by_tier.get(tier, 0.15)

        # 1. Simulated Patram Markdown: preserves tables, light confusable noise on hard
        pm_text = _inject_ocr_noise(
            markdown,
            rng,
            char_noise_rate=tier_noise * 0.25,
            space_in_ref=(tier == "hard"),
        )
        store.put(
            PageText(
                page_id=page_id,
                text=pm_text,
                reader_name="demo_sim_patram_markdown",
                mode="markdown",
                metadata={"simulated": True, "tier": tier},
            )
        )

        # 2. Simulated Patram OCR: flattens tables, moderate noise on hard scans
        po_flat = _flatten_markdown_tables(markdown)
        po_text = _inject_ocr_noise(
            po_flat,
            rng,
            char_noise_rate=tier_noise * 0.45,
            space_in_ref=(tier in {"medium", "hard"}),
        )
        store.put(
            PageText(
                page_id=page_id,
                text=po_text,
                reader_name="demo_sim_patram_ocr",
                mode="ocr",
                metadata={"simulated": True, "tier": tier},
            )
        )

        # 3. Simulated Tesseract: flattens tables + stronger scan noise on medium/hard
        ts_flat = _flatten_markdown_tables(markdown)
        ts_text = _inject_ocr_noise(
            ts_flat,
            rng,
            char_noise_rate=tier_noise * 0.90,
            space_in_ref=(tier in {"medium", "hard"}),
        )
        ts_text = _garble_hard_table_values(ts_text, rng, rate=0.55 if tier == "hard" else 0.0)
        store.put(
            PageText(
                page_id=page_id,
                text=ts_text,
                reader_name="demo_sim_tesseract",
                mode="ocr",
                metadata={"simulated": True, "tier": tier},
            )
        )

    return store

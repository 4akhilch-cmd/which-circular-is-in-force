"""Answer writers: Patram in small steps (default), Patram in one step, and a rule-based baseline."""

from __future__ import annotations

from pathlib import Path

from inforce.answer.base import Answerer, extract_as_of_date
from inforce.answer.extractive import ExtractiveAnswerer, ExtractiveBaselineAnswerer
from inforce.answer.patram import (
    CachedPatramAnswerer,
    PatramAnswerer,
    make_answer_cache_key,
)
from inforce.answer.stepped import SteppedPatramAnswerer
from inforce.readers.cached import CacheStore
from inforce.readers.patram import DEFAULT_PATRAM_MODEL


def default_answerer(
    model_id: str = DEFAULT_PATRAM_MODEL,
    answer_cache: CacheStore | str | Path | None = None,
    config_tag: str = "",
) -> Answerer:
    """Return the default answerer for real use (SteppedPatramAnswerer, or cached replay if given)."""
    if answer_cache is not None:
        return CachedPatramAnswerer(cache=answer_cache, config_tag=config_tag)
    return SteppedPatramAnswerer(model=PatramAnswerer(model_id=model_id))


__all__ = [
    "Answerer",
    "CachedPatramAnswerer",
    "ExtractiveAnswerer",
    "ExtractiveBaselineAnswerer",
    "PatramAnswerer",
    "SteppedPatramAnswerer",
    "default_answerer",
    "extract_as_of_date",
    "make_answer_cache_key",
]

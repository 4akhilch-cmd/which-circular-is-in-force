"""Answerer interface and date-query helpers."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import date

from inforce.links.chain import SupersessionChain
from inforce.links.extract import parse_date_string
from inforce.models import AnswerResult, RetrievalHit
from inforce.quality import PageQuality
from inforce.retrieve.chunkers import PageInput

_AS_OF_RE = re.compile(
    r"(?:as\s+of|as\s+on|effective\s+on|on\s+date|on)\s+"
    r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+,?\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{1,2}[/.]\d{1,2}[/.]\d{4})",
    re.IGNORECASE,
)


def extract_as_of_date(question: str) -> date | None:
    """Extract an explicit `as of <date>` constraint from a natural-language question."""
    match = _AS_OF_RE.search(question)
    if not match:
        return None
    return parse_date_string(match.group(1))


def strip_as_of_clause(question: str) -> str:
    """Remove an explicit `as of <date>` constraint from a question for content matching."""
    cleaned = _AS_OF_RE.sub(" ", question)
    cleaned = re.sub(r"^\s*[,;:\-]+\s*", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def format_uncertainty_note(chain: SupersessionChain, circular_no: str) -> str:
    """Return a concise uncertainty note if `circular_no`'s supersession chain is uncertain."""
    unresolved = chain.unresolved_references(circular_no)
    if not unresolved:
        return ""
    refs = ", ".join(f"{u.source_circular} {u.relation} '{u.raw_reference}'" for u in unresolved[:2])
    return f"supersession chain uncertain: unresolved reference ({refs})"


class Answerer(ABC):
    """Interface for producing grounded, cited answers from retrieved circular chunks."""

    name: str = "base"

    @abstractmethod
    def answer(
        self,
        question: str,
        hits: list[RetrievalHit],
        chain: SupersessionChain,
        as_of: date | None = None,
        pages_by_circular: Mapping[str, list[PageInput]] | None = None,
        page_quality: Mapping[str, PageQuality] | None = None,
    ) -> AnswerResult:
        """Produce a structured AnswerResult, 'unreadable, send for review', or 'not found'."""

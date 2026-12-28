"""Shared data models for the inforce circular QA system."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any


@dataclass(frozen=True)
class PageText:
    """Output of a document reader for a single page image."""

    page_id: str
    text: str
    reader_name: str
    mode: str = "ocr"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageText":
        return cls(
            page_id=data["page_id"],
            text=data["text"],
            reader_name=data["reader_name"],
            mode=data.get("mode", "ocr"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class SupersessionLink:
    """Directed regulatory relationship from a newer circular to an older one."""

    source_circular: str
    target_circular: str
    relation: str  # "supersedes" or "amends"
    raw_reference: str = ""


@dataclass(frozen=True)
class UnresolvedReference:
    """A supersession/amendment reference that could not be resolved unambiguously."""

    source_circular: str
    relation: str  # "supersedes" or "amends"
    raw_reference: str


@dataclass(frozen=True)
class CircularMeta:
    """Extracted metadata for a circular across its pages."""

    circular_no: str
    issue_date: date | None
    title: str = ""
    pages: tuple[str, ...] = ()
    links: tuple[SupersessionLink, ...] = ()
    unresolved_refs: tuple[UnresolvedReference, ...] = ()


@dataclass(frozen=True)
class Chunk:
    """A retrievable text unit tied to a specific circular and page."""

    chunk_id: str
    circular_no: str
    page_id: str
    page_num: int
    text: str
    chunk_type: str  # "page", "paragraph", "table"
    heading: str = ""
    image_path: str = ""


@dataclass(frozen=True)
class RetrievalHit:
    """Ranked retrieval result for a query."""

    chunk: Chunk
    score: float
    status: str = "unknown"  # "current", "amended", "superseded", "not_yet_effective"


@dataclass(frozen=True)
class Citation:
    """Page-level citation formatted as [circular_no, p. page_num]."""

    circular_no: str
    page_num: int
    page_id: str = ""
    image_path: str = ""

    def format(self) -> str:
        return f"[{self.circular_no}, p. {self.page_num}]"


@dataclass(frozen=True)
class AnswerResult:
    """Structured answer returned by an Answerer."""

    answer: str
    citations: tuple[Citation, ...] = ()
    replaced_value: str | None = None
    replaced_citation: Citation | None = None
    is_not_found: bool = False
    source_circular: str | None = None
    source_status: str | None = None
    evidence: str = ""
    is_unreadable: bool = False
    review_reasons: tuple[str, ...] = ()
    chain_uncertain: bool = False
    uncertainty_note: str = ""

    def format_citations(self) -> str:
        return " ".join(c.format() for c in self.citations)


@dataclass(frozen=True)
class Question:
    """Benchmark question with gold answer, citation, and category."""

    question_id: str
    question: str
    qtype: str  # current, as_of_date, what_changed, not_found, hindi
    gold_answer: str
    gold_circular: str | None
    gold_page: int | None
    as_of: str | None = None
    gold_replaced_value: str | None = None
    stale_values: tuple[str, ...] = ()
    chain_id: str = ""
    degradation_tier: str = "clean"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stale_values"] = list(self.stale_values)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Question":
        return cls(
            question_id=data["question_id"],
            question=data["question"],
            qtype=data["qtype"],
            gold_answer=data["gold_answer"],
            gold_circular=data.get("gold_circular"),
            gold_page=data.get("gold_page"),
            as_of=data.get("as_of"),
            gold_replaced_value=data.get("gold_replaced_value"),
            stale_values=tuple(data.get("stale_values", ())),
            chain_id=data.get("chain_id", ""),
            degradation_tier=data.get("degradation_tier", "clean"),
        )

"""Data models for clause-level document trees, amendment operations, and as-of queries."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Citation:
    """Source citation pointing to a document filename and 1-indexed page number."""

    source_file: str
    page: int
    label: str = ""

    def format(self) -> str:
        base = f"{self.source_file}, p. {self.page}"
        return f"{base} ({self.label})" if self.label else base


@dataclass
class ClauseNode:
    """Single node in a regulatory document tree (chapter, paragraph, sub-para, clause, proviso)."""

    node_id: str
    kind: str  # chapter | section | paragraph | sub_paragraph | clause | sub_clause | proviso
    label: str
    text: str
    page: int
    source_file: str
    parent_id: str | None = None
    chapter_id: str | None = None
    children: list[str] = field(default_factory=list)
    provisos: list[ClauseNode] = field(default_factory=list)


@dataclass
class DocumentTree:
    """Parsed clause hierarchy of a base regulatory document."""

    source_file: str
    title: str
    circular_no: str | None
    issue_date: date | None
    nodes: dict[str, ClauseNode] = field(default_factory=dict)
    root_order: list[str] = field(default_factory=list)
    chapters: dict[str, ClauseNode] = field(default_factory=dict)


@dataclass(frozen=True)
class AmendmentOp:
    """Single structured amendment operation parsed from an amending direction."""

    index: int
    op_type: str
    target: str
    target_ids: tuple[str, ...] = ()
    old_text: str | None = None
    new_text: str | None = None
    inserted_blocks: tuple[tuple[str, str, int], ...] = ()
    proviso_ordinal: str | None = None
    raw_instruction: str = ""
    page: int = 1
    source_file: str = ""
    reason: str | None = None


@dataclass(frozen=True)
class AmendmentDoc:
    """Parsed amending direction with effective date, base reference, and operations."""

    source_file: str
    circular_no: str | None
    issue_date: date | None
    effective_date: date | None
    base_title: str | None
    base_id: str | None
    operations: tuple[AmendmentOp, ...]


@dataclass(frozen=True)
class UnappliedOp:
    """Record of an amendment operation that could not be parsed or anchored."""

    op: AmendmentOp
    reason: str
    touched_targets: tuple[str, ...] = ()


@dataclass(frozen=True)
class PendingChange:
    """A future amendment operation effective after the query date."""

    effective_date: date
    op_type: str
    description: str
    citation: Citation


@dataclass(frozen=True)
class ClauseQueryResult:
    """Result of querying a paragraph/sub-paragraph/clause/chapter as of a given date."""

    para_id: str
    as_of: date
    status: str  # unchanged | amended | inserted | deleted | pending | uncertain
    text: str
    base_citation: Citation | None
    amendment_citations: tuple[Citation, ...] = ()
    pending_changes: tuple[PendingChange, ...] = ()
    note: str = ""

"""Clause-level document tree parsing, amendment parsing, and as-of application."""

from inforce.clauses.amendment_parser import (
    parse_amendment_blocks,
    parse_amendment_html,
    parse_amendment_pages,
)
from inforce.clauses.apply import AppliedDocument, apply_amendments, query_clause
from inforce.clauses.base_parser import (
    parse_base_blocks,
    parse_base_html,
    parse_base_pages,
    parse_fragment_blocks,
)
from inforce.clauses.models import (
    AmendmentDoc,
    AmendmentOp,
    Citation,
    ClauseNode,
    ClauseQueryResult,
    DocumentTree,
    PendingChange,
    UnappliedOp,
)
from inforce.clauses.normalize import (
    expand_para_range,
    normalize_chapter_key,
    normalize_para_id,
)
from inforce.clauses.reader_bridge import (
    markdown_to_clause_text,
    pages_to_clause_blocks,
    parse_amendment_with_reader,
    parse_base_with_reader,
    read_clause_document,
    reader_display_name,
    render_clause_document_pages,
)

__all__ = [
    "AmendmentDoc",
    "AmendmentOp",
    "AppliedDocument",
    "Citation",
    "ClauseNode",
    "ClauseQueryResult",
    "DocumentTree",
    "PendingChange",
    "UnappliedOp",
    "apply_amendments",
    "expand_para_range",
    "markdown_to_clause_text",
    "normalize_chapter_key",
    "normalize_para_id",
    "pages_to_clause_blocks",
    "parse_amendment_blocks",
    "parse_amendment_html",
    "parse_amendment_pages",
    "parse_amendment_with_reader",
    "parse_base_blocks",
    "parse_base_html",
    "parse_base_pages",
    "parse_base_with_reader",
    "parse_fragment_blocks",
    "query_clause",
    "read_clause_document",
    "reader_display_name",
    "render_clause_document_pages",
]

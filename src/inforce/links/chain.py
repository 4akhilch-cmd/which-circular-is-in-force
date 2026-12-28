"""Supersession/amendment/repeal chain construction, uncertainty tracking, and as-of status."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date

from inforce.links.extract import extract_page_signals, parse_date_string
from inforce.links.fuzzy import match_known_circular
from inforce.models import CircularMeta, PageText, SupersessionLink, UnresolvedReference

_TITLE_TOK_RE = re.compile(r"[a-z0-9]{2,}")


def _title_tokens(title: str) -> set[str]:
    return set(_TITLE_TOK_RE.findall(title.lower()))


def _normalize_title_key(text: str) -> str:
    cleaned = text.lower().replace("–", "-").replace("—", "-")
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _titles_related(title_a: str, title_b: str) -> bool:
    if not title_a or not title_b:
        return False
    ta = _title_tokens(title_a)
    tb = _title_tokens(title_b)
    if not ta or not tb:
        return False
    return (len(ta & tb) / min(len(ta), len(tb))) >= 0.6


class SupersessionChain:
    """Directed graph of document versions with `as_of` status and uncertainty checks."""

    def __init__(self, circulars: Iterable[CircularMeta]) -> None:
        self.circulars: dict[str, CircularMeta] = {c.circular_no: c for c in circulars}
        self._outgoing: dict[str, list[SupersessionLink]] = defaultdict(list)
        self._incoming: dict[str, list[SupersessionLink]] = defaultdict(list)
        self._unresolved: dict[str, list[UnresolvedReference]] = defaultdict(list)
        for meta in self.circulars.values():
            for link in meta.links:
                if link.source_circular == link.target_circular:
                    continue
                self._outgoing[link.source_circular].append(link)
                self._incoming[link.target_circular].append(link)
            for uref in meta.unresolved_refs:
                self._unresolved[meta.circular_no].append(uref)

    def _is_active_at(self, circular_no: str, as_of: date | None) -> bool:
        meta = self.circulars.get(circular_no)
        if meta is None:
            return False
        if as_of is None or meta.issue_date is None:
            return True
        return meta.issue_date <= as_of

    def status(self, circular_no: str, as_of: date | None = None) -> str:
        """Return 'current', 'amended', 'superseded', 'repealed', 'not_yet_effective', or 'unknown'."""
        if circular_no not in self.circulars:
            return "unknown"
        if not self._is_active_at(circular_no, as_of):
            return "not_yet_effective"

        active_incoming = [
            link
            for link in self._incoming.get(circular_no, ())
            if self._is_active_at(link.source_circular, as_of)
        ]
        if any(link.relation == "repeals" for link in active_incoming):
            return "repealed"
        if any(link.relation == "supersedes" for link in active_incoming):
            return "superseded"
        if any(link.relation == "amends" for link in active_incoming):
            return "amended"
        return "current"

    def is_in_force(self, circular_no: str, as_of: date | None = None) -> bool:
        return self.status(circular_no, as_of) in {"current", "amended"}

    def is_superseded(self, circular_no: str, as_of: date | None = None) -> bool:
        return self.status(circular_no, as_of) in {"superseded", "repealed"}

    def in_force_circulars(self, as_of: date | None = None) -> list[str]:
        return sorted(cno for cno in self.circulars if self.is_in_force(cno, as_of))

    def predecessors(self, circular_no: str) -> list[SupersessionLink]:
        return list(self._outgoing.get(circular_no, ()))

    def successors(
        self,
        circular_no: str,
        as_of: date | None = None,
    ) -> list[SupersessionLink]:
        return [
            link
            for link in self._incoming.get(circular_no, ())
            if self._is_active_at(link.source_circular, as_of)
        ]

    def chain_for(self, circular_no: str) -> list[str]:
        if circular_no not in self.circulars:
            return []
        visited: set[str] = set()
        stack = [circular_no]
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            for link in self._outgoing.get(node, ()):
                if link.target_circular in self.circulars:
                    stack.append(link.target_circular)
            for link in self._incoming.get(node, ()):
                if link.source_circular in self.circulars:
                    stack.append(link.source_circular)
        return sorted(
            visited,
            key=lambda cno: (self.circulars[cno].issue_date or date.min, cno),
        )

    def unresolved_references(self, circular_no: str | None = None) -> list[UnresolvedReference]:
        if circular_no is None:
            return [u for refs in self._unresolved.values() for u in refs]
        if circular_no not in self.circulars:
            return []

        lineage = set(self.chain_for(circular_no))
        out: list[UnresolvedReference] = []
        seen: set[UnresolvedReference] = set()
        for cno in lineage:
            for uref in self._unresolved.get(cno, ()):
                if uref not in seen:
                    seen.add(uref)
                    out.append(uref)

        title = self.circulars[circular_no].title
        if title:
            for other_cno, urefs in self._unresolved.items():
                if other_cno in lineage or not urefs:
                    continue
                if _titles_related(title, self.circulars[other_cno].title):
                    for uref in urefs:
                        if uref not in seen:
                            seen.add(uref)
                            out.append(uref)
        return out

    def is_chain_uncertain(self, circular_no: str) -> bool:
        return len(self.unresolved_references(circular_no)) > 0

    def has_unresolved_references(self) -> bool:
        return any(bool(v) for v in self._unresolved.values())


def _match_title_ref(raw_ref: str, title_to_cno: dict[str, list[str]]) -> str | None:
    norm = _normalize_title_key(raw_ref)
    if not norm:
        return None
    exact = title_to_cno.get(norm)
    if exact and len(exact) == 1:
        return exact[0]
    return None


def _match_quoted_date(
    raw_ref: str,
    source: Mapping[str, object],
    unnumbered: Mapping[str, Mapping[str, object]],
) -> str | None:
    """Match a reference to a document whose own number was unreadable.

    The citing circular quotes the old one's date ("... dated 5 August 2021"). If exactly one
    unnumbered document has that date and the same title, that is the one it replaces.
    """
    after = str(source["text"]).split(raw_ref, 1)
    quoted = re.match(r"\W*(?:dated|of)\s+([^\n;]{6,24})", after[1], re.IGNORECASE) if len(after) == 2 else None
    when = parse_date_string(quoted.group(1)) if quoted else None
    title = _normalize_title_key(str(source["title"]))
    if when is None or not title:
        return None
    hits = [
        cno for cno, info in unnumbered.items()
        if info["issue_date"] == when and _normalize_title_key(str(info["title"])) == title
    ]
    return hits[0] if len(hits) == 1 else None


def build_chain_from_pages(
    pages_by_doc: Mapping[str, list[PageText]],
    known_numbers: Iterable[str] | None = None,
) -> tuple[SupersessionChain, dict[str, str]]:
    """Build a SupersessionChain from reader outputs in two passes (IDs + titles)."""
    extracted: dict[str, dict[str, object]] = {}
    discovered: list[str] = list(known_numbers) if known_numbers else []
    title_to_cno: dict[str, list[str]] = defaultdict(list)

    for doc_id, pages in pages_by_doc.items():
        combined_text = "\n\n".join(p.text for p in pages)
        first_signals = extract_page_signals(pages[0].text if pages else "")
        all_signals = extract_page_signals(combined_text)

        raw_cno = first_signals["circular_no"] or all_signals["circular_no"] or doc_id
        cno = str(raw_cno)
        if known_numbers:
            matched = match_known_circular(cno, known_numbers)
            if matched:
                cno = matched
        if cno not in discovered:
            discovered.append(cno)

        title = str(first_signals["title"] or all_signals["title"])
        t_key = _normalize_title_key(title)
        if t_key and cno not in title_to_cno[t_key]:
            title_to_cno[t_key].append(cno)

        extracted[doc_id] = {
            "circular_no": cno,
            "issue_date": first_signals["issue_date"] or all_signals["issue_date"],
            "title": title,
            "raw_refs": all_signals["raw_refs"],
            "page_ids": tuple(p.page_id for p in pages),
            "text": combined_text,
        }

    known_set = list(dict.fromkeys(discovered))
    unnumbered = {doc_id: info for doc_id, info in extracted.items() if info["circular_no"] == doc_id}
    doc_to_cno: dict[str, str] = {}
    metas: dict[str, CircularMeta] = {}

    for doc_id, info in extracted.items():
        cno = str(info["circular_no"])
        doc_to_cno[doc_id] = cno
        resolved_links: list[SupersessionLink] = []
        unresolved_refs: list[UnresolvedReference] = []
        seen_links: set[tuple[str, str]] = set()
        seen_unresolved: set[tuple[str, str]] = set()

        for relation, raw_ref in info["raw_refs"]:  # type: ignore[union-attr]
            target = (
                match_known_circular(raw_ref, known_set)
                or _match_title_ref(raw_ref, title_to_cno)
                or _match_quoted_date(raw_ref, info, unnumbered)
            )
            if target and target != cno:
                if (relation, target) not in seen_links:
                    seen_links.add((relation, target))
                    resolved_links.append(
                        SupersessionLink(
                            source_circular=cno,
                            target_circular=target,
                            relation=relation,
                            raw_reference=raw_ref,
                        )
                    )
            elif target is None:
                key = (relation, raw_ref)
                if key not in seen_unresolved:
                    seen_unresolved.add(key)
                    unresolved_refs.append(
                        UnresolvedReference(
                            source_circular=cno,
                            relation=relation,
                            raw_reference=raw_ref,
                        )
                    )

        metas[cno] = CircularMeta(
            circular_no=cno,
            issue_date=info["issue_date"],  # type: ignore[arg-type]
            title=str(info["title"]),
            pages=info["page_ids"],  # type: ignore[arg-type]
            links=tuple(resolved_links),
            unresolved_refs=tuple(unresolved_refs),
        )

    return SupersessionChain(metas.values()), doc_to_cno

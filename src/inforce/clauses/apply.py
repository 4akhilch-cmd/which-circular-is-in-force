"""Apply parsed AmendmentDocs to a DocumentTree as of a date and answer clause queries."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Sequence

from inforce.clauses.base_parser import parse_fragment_blocks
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
from inforce.clauses.normalize import build_fuzzy_pattern, normalize_para_id, parent_para_id

_ORDINAL_TO_IDX = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4, "5th": 4, "sixth": 5, "6th": 5}


@dataclass
class AppliedDocument:
    """State of a base DocumentTree after applying amendments as of a query date."""

    as_of: date
    tree: DocumentTree
    statuses: dict[str, str] = field(default_factory=dict)
    amendment_citations: dict[str, list[Citation]] = field(default_factory=dict)
    applied_ops: list[AmendmentOp] = field(default_factory=list)
    unapplied_ops: list[UnappliedOp] = field(default_factory=list)
    pending_by_target: dict[str, list[PendingChange]] = field(default_factory=dict)
    uncertain_reasons: dict[str, list[str]] = field(default_factory=dict)
    uncertain_citations: dict[str, list[Citation]] = field(default_factory=dict)
    deleted_effective: dict[str, date] = field(default_factory=dict)


def _replace_text_in_node(node: ClauseNode, old_text: str, new_text: str) -> bool:
    pat = build_fuzzy_pattern(old_text)
    replaced = False
    for holder in (node, *node.provisos):
        if pat.search(holder.text):
            holder.text = re.sub(r"[ \t]{2,}", " ", pat.sub(lambda _: new_text, holder.text)).strip()
            replaced = True
    return replaced


def _collect_descendants(tree: DocumentTree, node_id: str) -> list[str]:
    out = [node_id]
    node = tree.nodes.get(node_id)
    if node:
        for cid in node.children:
            out.extend(_collect_descendants(tree, cid))
    return out


def _mark_uncertain(state: AppliedDocument, op: AmendmentOp, reason: str) -> None:
    touched: list[str] = []
    cit = Citation(op.source_file, op.page, f"op {op.index}")
    for tid in list(op.target_ids) or ([op.target] if op.target else []):
        for desc in _collect_descendants(state.tree, tid):
            if desc not in touched:
                touched.append(desc)
        anc = parent_para_id(tid)
        while anc:
            if anc not in touched:
                touched.append(anc)
            anc = parent_para_id(anc)
    state.unapplied_ops.append(UnappliedOp(op=op, reason=reason, touched_targets=tuple(touched)))
    for tid in touched:
        state.uncertain_reasons.setdefault(tid, []).append(f"op {op.index}: {reason}")
        state.uncertain_citations.setdefault(tid, []).append(cit)


def _record_applied(state: AppliedDocument, op: AmendmentOp, touched_ids: Sequence[str], status: str, eff: date) -> None:
    cit = Citation(op.source_file, op.page, f"op {op.index}")
    state.applied_ops.append(op)
    for tid in touched_ids:
        state.statuses[tid] = status
        state.amendment_citations.setdefault(tid, []).append(cit)
        if status == "deleted":
            state.deleted_effective[tid] = eff


def _apply_proviso_op(state: AppliedDocument, op: AmendmentOp, eff: date) -> None:
    node = state.tree.nodes.get(op.target)
    if node is None:
        return _mark_uncertain(state, op, f"target '{op.target}' not found in base document")
    if op.op_type == "insert_proviso":
        p_id = f"{node.node_id}:proviso:{len(node.provisos) + 1}"
        node.provisos.append(ClauseNode(p_id, "proviso", "Proviso", op.new_text or "", op.page, op.source_file, parent_id=node.node_id, chapter_id=node.chapter_id))
        return _record_applied(state, op, [op.target], "amended", eff)
    if not node.provisos:
        return _mark_uncertain(state, op, f"no proviso found on '{op.target}'")
    if op.proviso_ordinal is None:
        if len(node.provisos) > 1:
            return _mark_uncertain(state, op, f"ambiguous: '{op.target}' has {len(node.provisos)} provisos and instruction does not specify which")
        idx = 0
    else:
        idx = _ORDINAL_TO_IDX.get(op.proviso_ordinal, -1)
        if not (0 <= idx < len(node.provisos)):
            return _mark_uncertain(state, op, f"proviso ordinal '{op.proviso_ordinal}' out of range ({len(node.provisos)} provisos)")
    if op.op_type == "delete_proviso":
        node.provisos.pop(idx)
    else:
        node.provisos[idx].text, node.provisos[idx].page, node.provisos[idx].source_file = op.new_text or "", op.page, op.source_file
    _record_applied(state, op, [op.target], "amended", eff)


def _splice_order(tree: DocumentTree, anchor: ClauseNode, anchor_parent: str | None, frag: DocumentTree, *, before: bool) -> None:
    if anchor_parent and anchor_parent in tree.nodes:
        siblings = tree.nodes[anchor_parent].children
        added = [nid for nid, n in frag.nodes.items() if n.parent_id == anchor_parent and nid not in siblings]
    else:
        siblings = tree.root_order
        added = [nid for nid in frag.root_order if nid not in siblings]
    if added:
        pos = siblings.index(anchor.node_id) if anchor.node_id in siblings else len(siblings)
        siblings[pos if before else pos + 1 : pos if before else pos + 1] = added


def _apply_insert_op(state: AppliedDocument, op: AmendmentOp, eff: date) -> None:
    anchor = state.tree.nodes.get(op.target)
    if anchor is None:
        return _mark_uncertain(state, op, f"insert anchor '{op.target}' not found in base document")
    anchor_parent = anchor.parent_id if anchor.kind in {"sub_paragraph", "clause", "sub_clause"} else None
    frag = parse_fragment_blocks(list(op.inserted_blocks), source_file=op.source_file, anchor_parent_id=anchor_parent)
    if not frag.nodes:
        return _mark_uncertain(state, op, "could not parse inserted blocks into clause nodes")
    for nid, fnode in frag.nodes.items():
        if nid in state.tree.nodes and fnode.kind == "chapter":
            continue
        state.tree.nodes[nid] = fnode
        if fnode.kind in {"chapter", "section"}:
            state.tree.chapters[nid.split(":", 1)[1]] = fnode
        state.statuses[nid] = "inserted"
        state.amendment_citations.setdefault(nid, []).append(Citation(op.source_file, fnode.page, f"op {op.index}"))
    _splice_order(state.tree, anchor, anchor_parent, frag, before=(op.op_type == "insert_before"))
    state.applied_ops.append(op)
    if anchor_parent and anchor_parent in state.tree.nodes:
        state.amendment_citations.setdefault(anchor_parent, []).append(Citation(op.source_file, op.page, f"op {op.index}"))


def _apply_delete_or_text_op(state: AppliedDocument, op: AmendmentOp, eff: date) -> None:
    missing = [tid for tid in op.target_ids if tid not in state.tree.nodes]
    if missing:
        return _mark_uncertain(state, op, f"target(s) {', '.join(missing)} not found in base document")
    if op.op_type == "delete":
        all_del = [d for tid in op.target_ids for d in _collect_descendants(state.tree, tid)]
        return _record_applied(state, op, all_del, "deleted", eff)
    unmatched = [tid for tid in op.target_ids if not _replace_text_in_node(state.tree.nodes[tid], op.old_text or "", op.new_text or "")]
    if unmatched:
        return _mark_uncertain(state, op, f"text {op.old_text!r} not found in {', '.join(unmatched)}")
    _record_applied(state, op, op.target_ids, "amended", eff)


def _apply_one_op(state: AppliedDocument, op: AmendmentOp, eff: date) -> None:
    if op.op_type == "unparsed":
        _mark_uncertain(state, op, op.reason or "unparsed operation")
    elif op.op_type in {"delete", "substitute_words", "delete_text"}:
        _apply_delete_or_text_op(state, op, eff)
    elif op.op_type in {"rename_chapter", "substitute_node"}:
        node = state.tree.nodes.get(op.target)
        if node is None:
            return _mark_uncertain(state, op, f"target '{op.target}' not found in base document")
        node.text = op.new_text or ""
        _record_applied(state, op, [op.target], "amended", eff)
    elif op.op_type in {"substitute_proviso", "delete_proviso", "insert_proviso"}:
        _apply_proviso_op(state, op, eff)
    elif op.op_type in {"insert_after", "insert_before"}:
        _apply_insert_op(state, op, eff)
    else:
        _mark_uncertain(state, op, f"unsupported op_type '{op.op_type}'")


def _register_pending(state: AppliedDocument, amend: AmendmentDoc) -> None:
    assert amend.effective_date is not None
    for op in amend.operations:
        chg = PendingChange(amend.effective_date, op.op_type, op.raw_instruction, Citation(op.source_file, op.page, f"op {op.index}"))
        targets = list(op.target_ids) or ([op.target] if op.target else [])
        if op.op_type in {"insert_after", "insert_before"} and op.inserted_blocks:
            anchor = state.tree.nodes.get(op.target)
            ap = anchor.parent_id if anchor and anchor.kind in {"sub_paragraph", "clause", "sub_clause"} else None
            targets.extend(parse_fragment_blocks(list(op.inserted_blocks), source_file=op.source_file, anchor_parent_id=ap).nodes.keys())
        for tid in dict.fromkeys(targets):
            state.pending_by_target.setdefault(tid, []).append(chg)


def apply_amendments(base: DocumentTree, amendments: Sequence[AmendmentDoc], as_of: date) -> AppliedDocument:
    """Apply all amendments effective on or before `as_of` and record future/unapplied ones."""
    state = AppliedDocument(as_of=as_of, tree=copy.deepcopy(base))
    ordered = sorted(amendments, key=lambda a: (a.effective_date or a.issue_date or date.min, a.source_file))
    for amend in ordered:
        if amend.effective_date is None:
            for op in amend.operations:
                _mark_uncertain(state, op, "amendment has no effective date")
        elif amend.effective_date <= as_of:
            for op in amend.operations:
                _apply_one_op(state, op, amend.effective_date)
        else:
            _register_pending(state, amend)
    return state


def _render_node_text(state: AppliedDocument, node: ClauseNode) -> str:
    head = f"{node.label}. {node.text}" if node.kind == "paragraph" else f"{node.label}: {node.text}" if node.kind in {"chapter", "section"} else f"{node.label} {node.text}".strip()
    lines = [head, *(p.text for p in node.provisos)]
    for cid in node.children:
        if state.statuses.get(cid) != "deleted" and cid in state.tree.nodes:
            lines.append(_render_node_text(state, state.tree.nodes[cid]))
    return "\n".join(lines)


def query_clause(applied: AppliedDocument, para_ref: str) -> ClauseQueryResult:
    """Query the in-force text, status, and citations for a paragraph/clause/chapter."""
    pid = normalize_para_id(para_ref)
    node = applied.tree.nodes.get(pid)
    base_cit = Citation(node.source_file, node.page, node.label) if (node and applied.statuses.get(pid) != "inserted") else None
    pending = tuple(applied.pending_by_target.get(pid, ()))

    if pid in applied.uncertain_reasons:
        reasons = "; ".join(applied.uncertain_reasons[pid])
        cits = tuple(applied.amendment_citations.get(pid, []) + applied.uncertain_citations.get(pid, []))
        return ClauseQueryResult(pid, applied.as_of, "uncertain", f"check the original — {reasons}", base_cit, cits, pending, f"Touched by unapplied amendment: {reasons}")
    if node is None:
        if pending and any(p.op_type in {"insert_after", "insert_before"} for p in pending):
            first = pending[0]
            return ClauseQueryResult(pid, applied.as_of, "pending", f"Not yet in force as of {applied.as_of.isoformat()}; will be inserted from {first.effective_date.isoformat()}.", None, tuple(p.citation for p in pending), pending, f"Pending insertion effective {first.effective_date.isoformat()}")
        return ClauseQueryResult(pid, applied.as_of, "uncertain", f"check the original — clause '{pid}' not found in base document.", None, tuple(p.citation for p in pending), pending, "Clause not found in base document")
    cits = tuple(applied.amendment_citations.get(pid, ()))
    if applied.statuses.get(pid) == "deleted":
        eff = applied.deleted_effective.get(pid)
        eff_str = f" effective {eff.isoformat()}" if eff else ""
        return ClauseQueryResult(pid, applied.as_of, "deleted", f"[Deleted{eff_str}]", base_cit, cits, pending, f"Deleted{eff_str}")
    rendered = _render_node_text(applied, node)
    if pending:
        first = pending[0]
        return ClauseQueryResult(pid, applied.as_of, "pending", rendered, base_cit, tuple(list(cits) + [p.citation for p in pending]), pending, f"Change pending from {first.effective_date.isoformat()}: {first.description}")
    return ClauseQueryResult(pid, applied.as_of, applied.statuses.get(pid, "unchanged"), rendered, base_cit, cits)

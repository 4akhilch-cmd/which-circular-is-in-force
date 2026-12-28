"""Parse a base regulatory document (HTML or paginated text) into a DocumentTree."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from inforce.clauses.models import ClauseNode, DocumentTree
from inforce.clauses.normalize import normalize_chapter_key, strip_outer_quotes
from inforce.loaders.rbi import block_page_numbers, extract_rbi_notification

_CHAPTER_RE = re.compile(
    r"^Chapter[\s:\-–—]+([IVXLCDM]+(?:\s*\([A-Za-z]\)|[A-Za-z])?)(?:[\s:\-–—]+(.*))?$",
    re.IGNORECASE,
)
_SECTION_HEAD_RE = re.compile(r"^([A-Z]\d?)\.\s+(.+)$")
_PARA_RE = re.compile(r"^(\d+[A-Za-z]?)\.\s+(.+)$")
_SUB_PARA_RE = re.compile(r"^\((\d+[a-z]?)\)\s*(.*)$")
_ROMAN_PAREN_RE = re.compile(r"^\((x{0,2}(?:ix|iv|v?i{0,3}))\)\s*(.*)$")
_ROMAN_DOT_RE = re.compile(r"^(x{0,2}(?:ix|iv|v?i{0,3}))\.\s+(.+)$")
_ALPHA_PAREN_RE = re.compile(r"^\(([a-z])\)\s*(.*)$")
_PROVISO_RE = re.compile(r"^Provided\s+(?:further\s+)?that\b", re.IGNORECASE)
_SIGNATORY_RE = re.compile(
    r"^\([A-Z][A-Za-z.\s]+\)\s*(?:\n\s*)?"
    r"(?:Chief General Manager|Executive Director|General Manager|Deputy Governor|Governor)",
)
_ANNEX_RE = re.compile(r"^(?:Annex(?:ure)?|Appendix|Schedule)\b", re.IGNORECASE)
_LINE_START_RE = re.compile(
    r"^(?:Chapter[\s:\-–—]+[IVXLCDM]+|[A-Z]\d?\.\s+|\d+[A-Za-z]?\.\s+|"
    r"\(\d+[a-z]?\)\s+|\([a-z]{1,4}\)\s+|Provided\s+(?:further\s+)?that\b)",
    re.IGNORECASE,
)
_LEADING_INT_RE = re.compile(r"^(\d+)")


def _leading_int(ref: str | None) -> int | None:
    if not ref:
        return None
    m = _LEADING_INT_RE.match(ref)
    return int(m.group(1)) if m else None


class _TreeBuilder:
    """Stateful builder turning ordered (css_class, text, page) blocks into ClauseNodes."""

    def __init__(self, tree: DocumentTree, anchor_parent_id: str | None = None) -> None:
        self.tree = tree
        self.cur_chapter: str | None = None
        self.cur_para = anchor_parent_id if anchor_parent_id and "(" not in anchor_parent_id else None
        self.cur_sub = anchor_parent_id if anchor_parent_id and "(" in anchor_parent_id else None
        self.cur_clause: str | None = None
        self.cur_active: str | None = anchor_parent_id
        self._last_child: dict[str, tuple[str, str]] = {}
        self.seen_paras = 0

    def _add_node(self, node: ClauseNode) -> None:
        if node.node_id in self.tree.nodes:
            return
        self.tree.nodes[node.node_id] = node
        if node.parent_id and node.parent_id in self.tree.nodes:
            self.tree.nodes[node.parent_id].children.append(node.node_id)
        elif node.parent_id is None:
            self.tree.root_order.append(node.node_id)
        if node.kind in {"chapter", "section"}:
            self.tree.chapters[node.node_id.split(":", 1)[1]] = node

    def _is_alpha_continuation(self, parent_id: str, letter: str) -> bool:
        prev = self._last_child.get(parent_id)
        return bool(
            prev
            and prev[0] == "alpha"
            and len(letter) == len(prev[1]) == 1
            and ord(letter) == ord(prev[1]) + 1
        )

    def _handle_chapter_or_section(self, cls: str, text: str, page: int) -> bool:
        m_ch = _CHAPTER_RE.match(text)
        if m_ch:
            key = normalize_chapter_key(m_ch.group(1)) or m_ch.group(1).upper()
            node_id = f"chapter:{key}"
            title = strip_outer_quotes((m_ch.group(2) or "").strip())
            self._add_node(ClauseNode(node_id, "chapter", f"Chapter {key}", title, page, self.tree.source_file))
            self.cur_chapter, self.cur_para, self.cur_sub, self.cur_clause, self.cur_active = node_id, None, None, None, node_id
            return True
        m_sec = _SECTION_HEAD_RE.match(text)
        if m_sec and (cls == "head" or (len(text) <= 100 and not text.endswith("."))):
            if self.cur_chapter:
                ch_key = self.cur_chapter.split(":", 1)[1]
                sec_id = f"chapter:{ch_key}-{m_sec.group(1)}"
                self._add_node(ClauseNode(sec_id, "section", f"Chapter {ch_key}-{m_sec.group(1)}", m_sec.group(2).strip(), page, self.tree.source_file, parent_id=self.cur_chapter, chapter_id=self.cur_chapter))
                self.cur_active = sec_id
            return True
        return False

    def _attach_child(self, parent: str, kind: str, lbl: str, body: str, page: int, *, is_clause: bool) -> bool:
        node_id = f"{parent}({lbl})"
        self._add_node(ClauseNode(node_id, kind, f"({lbl})", body, page, self.tree.source_file, parent_id=parent, chapter_id=self.cur_chapter))
        if is_clause:
            self.cur_clause = node_id
            self._last_child[parent] = ("roman", lbl)
        self.cur_active = node_id
        return True

    def _handle_sub_para(self, lbl: str, body: str, page: int) -> bool:
        if not self.cur_para:
            return False
        node_id = f"{self.cur_para}({lbl})"
        self._add_node(ClauseNode(node_id, "sub_paragraph", f"({lbl})", body, page, self.tree.source_file, parent_id=self.cur_para, chapter_id=self.cur_chapter))
        self.cur_sub, self.cur_clause, self.cur_active = node_id, None, node_id
        self._last_child[self.cur_para] = ("sub_paragraph", lbl)
        return True

    def _handle_para_num(self, num: str, body: str, page: int) -> None:
        cur_int, new_int = _leading_int(self.cur_para), _leading_int(num)
        if self.cur_para and cur_int is not None and new_int is not None and new_int < cur_int and num.isdigit():
            self._handle_sub_para(num, body, page)
            return
        self._add_node(ClauseNode(num, "paragraph", num, body, page, self.tree.source_file, chapter_id=self.cur_chapter))
        self.cur_para, self.cur_sub, self.cur_clause, self.cur_active = num, None, None, num
        self.seen_paras += 1

    def _handle_clause_or_alpha(self, text: str, page: int) -> bool:
        parent = self.cur_sub or self.cur_para
        if not parent:
            return False
        m_rp, m_rd = _ROMAN_PAREN_RE.match(text), _ROMAN_DOT_RE.match(text)
        if m_rp and m_rp.group(1) and not self._is_alpha_continuation(parent, m_rp.group(1)):
            return self._attach_child(parent, "clause", m_rp.group(1), m_rp.group(2).strip(), page, is_clause=True)
        if m_rd and m_rd.group(1):
            return self._attach_child(parent, "clause", m_rd.group(1), m_rd.group(2).strip(), page, is_clause=True)
        m_ap = _ALPHA_PAREN_RE.match(text)
        if m_ap:
            target = self.cur_clause or parent
            self._last_child[target] = ("alpha", m_ap.group(1))
            return self._attach_child(target, "sub_clause" if self.cur_clause else "clause", m_ap.group(1), m_ap.group(2).strip(), page, is_clause=False)
        return False

    def feed(self, cls: str, raw_text: str, page: int) -> None:
        text = raw_text.strip()
        if not text or self._handle_chapter_or_section(cls, text, page):
            return
        if m_para := _PARA_RE.match(text):
            self._handle_para_num(m_para.group(1), m_para.group(2).strip(), page)
            return
        if (m_sub := _SUB_PARA_RE.match(text)) and self._handle_sub_para(m_sub.group(1), m_sub.group(2).strip(), page):
            return
        if _PROVISO_RE.match(text) and self.cur_active in self.tree.nodes:
            host = self.tree.nodes[self.cur_active]
            host.provisos.append(ClauseNode(f"{host.node_id}:proviso:{len(host.provisos) + 1}", "proviso", "Proviso", text, page, self.tree.source_file, parent_id=host.node_id, chapter_id=self.cur_chapter))
            return
        if self._handle_clause_or_alpha(text, page):
            return
        if self.cur_active and self.cur_active in self.tree.nodes:
            active = self.tree.nodes[self.cur_active]
            active.text = f"{active.text}\n{text}".strip()


def _find_body_start(blocks: list[tuple[str, str, int]]) -> int:
    """Locate index where main numbered provisions begin (skipping preamble and ToC)."""
    for idx, (_, text, _) in enumerate(blocks):
        if re.match(r"^1\.\s+", text.strip()):
            start = idx
            for back in range(1, min(4, idx + 1)):
                prev = blocks[idx - back][1].strip()
                if _CHAPTER_RE.match(prev) or _SECTION_HEAD_RE.match(prev):
                    start = idx - back
                else:
                    break
            return start
    return 0


def parse_base_blocks(
    blocks: list[tuple[str, str, int]],
    *,
    source_file: str,
    title: str = "",
    circular_no: str | None = None,
    issue_date: date | None = None,
    skip_preamble: bool = True,
) -> DocumentTree:
    """Parse (css_class, text, page) blocks into a DocumentTree."""
    tree = DocumentTree(source_file=source_file, title=title, circular_no=circular_no, issue_date=issue_date)
    builder = _TreeBuilder(tree)
    start_idx = _find_body_start(blocks) if skip_preamble else 0
    for cls, text, page in blocks[start_idx:]:
        stripped = text.strip()
        if builder.seen_paras > 0 and _SIGNATORY_RE.match(stripped):
            break
        if builder.seen_paras >= 2 and len(stripped) <= 120 and _ANNEX_RE.match(stripped):
            break
        builder.feed(cls, stripped, page)
    return tree


def parse_fragment_blocks(
    blocks: list[tuple[str, str, int]],
    *,
    source_file: str,
    anchor_parent_id: str | None = None,
) -> DocumentTree:
    """Parse amendment insertion/substitution payload blocks into a mini DocumentTree."""
    tree = DocumentTree(source_file=source_file, title="", circular_no=None, issue_date=None)
    builder = _TreeBuilder(tree, anchor_parent_id=anchor_parent_id)
    for idx, (cls, txt, page) in enumerate(blocks):
        s = txt.strip()
        if idx == 0:
            s = s.lstrip('\u201c"')
        if idx == len(blocks) - 1:
            s = s.rstrip('\u201d"')
        builder.feed(cls, strip_outer_quotes(s) if len(blocks) == 1 else s.strip(), page)
    return tree


def parse_base_pages(
    pages: list[tuple[int, str]],
    *,
    source_file: str = "<memory>",
    title: str = "",
    circular_no: str | None = None,
    issue_date: date | None = None,
    skip_preamble: bool = True,
) -> DocumentTree:
    """Parse explicit (page_num, page_text) tuples into a DocumentTree."""
    blocks: list[tuple[str, str, int]] = []
    for page_num, page_text in pages:
        buf: list[str] = []
        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line or _LINE_START_RE.match(line):
                if buf:
                    blocks.append(("", " ".join(buf), page_num))
                    buf.clear()
                if line:
                    buf.append(line)
            else:
                buf.append(line)
        if buf:
            blocks.append(("", " ".join(buf), page_num))
    return parse_base_blocks(blocks, source_file=source_file, title=title, circular_no=circular_no, issue_date=issue_date, skip_preamble=skip_preamble)


def parse_base_html(html_path: str | Path) -> DocumentTree:
    """Load an RBI Master Direction HTML file and parse it into a DocumentTree."""
    notif = extract_rbi_notification(html_path)
    pages = block_page_numbers([t for _, t in notif.blocks])
    triples = [(cls, txt, pg) for (cls, txt), pg in zip(notif.blocks, pages)]
    issue_d = date.fromisoformat(notif.issue_date) if notif.issue_date else None
    return parse_base_blocks(triples, source_file=notif.source_file, title=notif.title, circular_no=notif.circular_no, issue_date=issue_d, skip_preamble=True)

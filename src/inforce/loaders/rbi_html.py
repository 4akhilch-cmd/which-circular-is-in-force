"""Encoding-aware HTML decoding and stdlib body parsing for RBI pages."""

from __future__ import annotations

import codecs
import re
from html.parser import HTMLParser

_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)
_META_CHARSET_RE = re.compile(rb"charset\s*=\s*['\"]?([A-Za-z0-9_\-]+)", re.IGNORECASE)
_UTF8_MULTIBYTE_RE = re.compile(rb"[\xe0-\xef][\x80-\xbf]{2}")
_BASE_DIR_LINK_RE = re.compile(r"BS_ViewMasDirections\.aspx\?id=(\d+)", re.IGNORECASE)
_ENCODING_ALIASES = {
    "iso-8859-1": "cp1252", "latin-1": "cp1252", "latin1": "cp1252",
    "windows-1252": "cp1252", "cp1252": "cp1252", "utf8": "utf-8", "utf-8": "utf-8",
}
_ROMAN_VALS = (
    (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
    (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
)


def _detect_meta_charset(raw: bytes) -> str | None:
    """Return normalized charset from HTML meta tags in the first 4 KB, if any."""
    match = _META_CHARSET_RE.search(raw[:4096])
    if not match:
        return None
    name = match.group(1).decode("ascii", errors="ignore").lower()
    return _ENCODING_ALIASES.get(name, name)


def _decode_utf8_with_cp1252_fallback(raw: bytes) -> str:
    """Decode UTF-8 while recovering stray single cp1252 bytes without U+FFFD."""
    out: list[str] = []
    pos = 0
    end = len(raw)
    while pos < end:
        try:
            out.append(raw[pos:].decode("utf-8"))
            break
        except UnicodeDecodeError as exc:
            if exc.start > 0:
                out.append(raw[pos : pos + exc.start].decode("utf-8"))
            bad = raw[pos + exc.start : pos + exc.start + 1]
            out.append(bad.decode("cp1252", errors="replace"))
            pos += exc.start + 1
    return "".join(out)


def decode_html_bytes(raw: bytes) -> str:
    """Detect encoding and decode HTML bytes without cp1252-to-U+FFFD mojibake."""
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")

    declared = _detect_meta_charset(raw)
    if declared and declared != "utf-8":
        try:
            raw.decode("utf-8")
            utf8_valid = True
        except UnicodeDecodeError:
            utf8_valid = False
        if not utf8_valid:
            try:
                return raw.decode(declared, errors="replace")
            except LookupError:
                return raw.decode("cp1252", errors="replace")

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        if _UTF8_MULTIBYTE_RE.search(raw):
            return _decode_utf8_with_cp1252_fallback(raw)
        return raw.decode("cp1252", errors="replace")


def _to_roman(num: int) -> str:
    out: list[str] = []
    rem = max(1, num)
    for val, sym in _ROMAN_VALS:
        while rem >= val:
            out.append(sym)
            rem -= val
    return "".join(out)


def _format_ol_label(idx: int, ol_type: str) -> str:
    if ol_type == "A":
        return chr(ord("A") + (idx - 1) % 26)
    if ol_type == "a":
        return chr(ord("a") + (idx - 1) % 26)
    if ol_type == "i":
        return _to_roman(idx)
    if ol_type == "I":
        return _to_roman(idx).upper()
    return str(idx)


def extract_base_direction_ids(raw_html: str) -> tuple[str, ...]:
    """Return unique Master Direction IDs linked via BS_ViewMasDirections.aspx?id=..."""
    seen: list[str] = []
    for mid in _BASE_DIR_LINK_RE.findall(raw_html):
        if mid not in seen:
            seen.append(mid)
    return tuple(seen)


class RbiBodyParser(HTMLParser):
    """Stdlib HTML parser isolating tr.tablecontent2 body for both notifications and base MDs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_header_title = False
        self._in_body = False
        self._body_done = False
        self._body_depth = 0
        self._skip_depth = 0
        self._cur_header: list[str] = []
        self._header_title = ""
        self._blocks: list[tuple[str, str]] = []
        self._cur: list[str] = []
        self._cur_cls = ""
        self._ol_stack: list[list[object]] = []
        self._base_links: list[str] = []

    def _flush(self) -> None:
        if not self._cur:
            return
        text = re.sub(r"[ \t]+", " ", "".join(self._cur))
        text = re.sub(r" *\n *", "\n", text).strip()
        self._cur.clear()
        cls = self._cur_cls
        self._cur_cls = ""
        if text:
            self._blocks.append((cls, text))

    def _handle_body_start(self, tag: str, attr_map: dict[str, str]) -> None:
        if tag == "a":
            href = attr_map.get("href", "")
            for mid in _BASE_DIR_LINK_RE.findall(href):
                if mid not in self._base_links:
                    self._base_links.append(mid)
            return
        if tag == "br":
            self._cur.append("\n")
        elif tag == "ol":
            self._flush()
            start = int(attr_map["start"]) - 1 if attr_map.get("start", "").isdigit() else 0
            self._ol_stack.append([attr_map.get("type", "1") or "1", start])
        elif tag == "li":
            self._flush()
            self._cur_cls = "li"
            if self._ol_stack:
                top = self._ol_stack[-1]
                top[1] = int(top[1]) + 1
                self._cur.append(f"({_format_ol_label(int(top[1]), str(top[0]))}) ")
            else:
                self._cur.append("- ")
        elif tag in {"p", "div", "tr"}:
            self._flush()
            self._cur_cls = attr_map.get("class", "").strip()
        elif tag == "img":
            alt = attr_map.get("alt", "").strip()
            if alt:
                self._flush()
                self._blocks.append(("img", f"[Figure: {alt}]"))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in {"script", "style"}:
            self._skip_depth += 1
            return
        if self._skip_depth or self._body_done:
            return

        if not self._in_body:
            cls = attr_map.get("class", "").split()
            if t == "td" and "tableheader" in cls and attr_map.get("align", "").lower() == "center":
                self._in_header_title = True
                self._cur_header = []
            elif t == "tr" and "tablecontent2" in cls:
                self._in_body = True
                self._body_depth = 1
            return

        if t not in _VOID_TAGS:
            self._body_depth += 1
        self._handle_body_start(t, attr_map)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if self._in_header_title and t == "td":
            self._in_header_title = False
            cand = re.sub(r"\s+", " ", "".join(self._cur_header)).strip()
            if cand:
                self._header_title = cand
            self._cur_header = []
        if not self._in_body:
            return
        if t in {"p", "li", "div", "tr"}:
            self._flush()
        elif t == "ol" and self._ol_stack:
            self._ol_stack.pop()
        if t not in _VOID_TAGS:
            self._body_depth -= 1
            if self._body_depth <= 0:
                self._flush()
                self._in_body = False
                self._body_done = True

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_header_title:
            self._cur_header.append(data)
        elif self._in_body:
            self._cur.append(data)

    @property
    def header_title(self) -> str:
        return self._header_title

    @property
    def blocks(self) -> tuple[tuple[str, str], ...]:
        self._flush()
        return tuple(self._blocks)

    @property
    def body_text(self) -> str:
        self._flush()
        return "\n\n".join(text for _, text in self._blocks)

    @property
    def base_links(self) -> tuple[str, ...]:
        return tuple(self._base_links)

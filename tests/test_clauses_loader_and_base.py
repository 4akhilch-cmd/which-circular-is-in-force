"""Tests for RBI base/encoding loader, clause base parser, and amendment parser."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from inforce.clauses.amendment_parser import parse_amendment_pages
from inforce.clauses.base_parser import parse_base_html, parse_base_pages
from inforce.clauses.normalize import expand_para_range, normalize_chapter_key, normalize_para_id
from inforce.loaders.rbi import extract_rbi_notification
from inforce.loaders.rbi_html import decode_html_bytes


def test_decode_html_bytes_handles_cp1252_and_mixed_utf8_without_fffd() -> None:
    cp1252_html = b"<html><meta charset='iso-8859-1'><body>Clause \x96 \x93test\x94 \x91ok\x92</body></html>"
    decoded = decode_html_bytes(cp1252_html)
    assert "\ufffd" not in decoded
    assert "\u2013" in decoded and "\u201c" in decoded and "\u201d" in decoded

    mixed = "UTF-8 rupee \u20b9 100 ".encode("utf-8") + b"and cp1252 dash \x96 end"
    decoded_mixed = decode_html_bytes(mixed)
    assert "\ufffd" not in decoded_mixed
    assert "\u20b9" in decoded_mixed and "\u2013" in decoded_mixed


def test_loader_reads_base_master_direction_without_notification_user(tmp_path: Path) -> None:
    base_html = (
        "<!DOCTYPE html><html><body><table>"
        '<tr><td align="center" class="tableheader">Sample Master Directions, 2025</td></tr>'
        '<tr class="tablecontent2"><td>'
        "<p>RBI/2025-26/101</p>"
        "<p>November 10, 2025</p>"
        '<p class="head">Chapter-I Preliminary</p>'
        "<p>1. These Directions apply to all sample entities.</p>"
        "<p>2. Definitions:</p>"
        "<p>(1) 'Board' means the Board of Directors.</p>"
        "<p>(2) 'Officer' means a designated officer.</p>"
        "</td></tr></table></body></html>"
    )
    path = tmp_path / "md_500.html"
    path.write_bytes(base_html.encode("cp1252"))
    notif = extract_rbi_notification(path)
    assert notif.title == "Sample Master Directions, 2025"
    assert notif.circular_no == "RBI/2025-26/101"
    assert "\ufffd" not in notif.body_text

    tree = parse_base_html(path)
    assert "chapter:I" in tree.nodes
    assert tree.nodes["1"].page == 1
    assert tree.nodes["2(1)"].parent_id == "2"
    assert tree.nodes["2(2)"].text.startswith("'Officer'")


def test_normalize_and_base_parser_nested_tree_and_pages() -> None:
    assert normalize_para_id("Sub-paragraph (1) of paragraph 6") == "6(1)"
    assert normalize_para_id("Clause (ii) of sub-paragraph (3) of paragraph 12") == "12(3)(ii)"
    assert normalize_chapter_key("Chapter IV-B") == "IV-B"
    assert expand_para_range("47", "50") == ["47", "48", "49", "50"]
    assert expand_para_range("29A", "29C") == ["29A", "29B", "29C"]

    pages = [
        (
            1,
            "Chapter-I Intro\n"
            "1. Short title.\n"
            "2. Applicability to sample entities.\n"
            "Provided that small entities are exempt.\n",
        ),
        (
            2,
            "Chapter-II Risk\n"
            "A. General\n"
            "10. Main rule on risk:\n"
            "(1) First sub-rule.\n"
            "(i) Clause one.\n"
            "(a) Sub-clause alpha.\n"
            "10A. Detailed framework\n"
            "1. Objective\n"
            "Audit focuses on key risks.\n",
        ),
    ]
    tree = parse_base_pages(pages, source_file="base.html")
    assert tree.nodes["2"].page == 1
    assert len(tree.nodes["2"].provisos) == 1
    assert tree.nodes["chapter:II-A"].title if hasattr(tree.nodes["chapter:II-A"], "title") else tree.nodes["chapter:II-A"].text == "General"
    assert tree.nodes["10(1)(i)(a)"].page == 2
    # Nested numeric item '1. Objective' under '10A' stays a sub-paragraph of 10A, not top-level '1'
    assert "10A(1)" in tree.nodes
    assert tree.nodes["1"].text == "Short title."


def test_amendment_parser_covers_all_operation_types_and_unparsed() -> None:
    pages = [
        (
            1,
            "(1) These Directions shall be called Sample Amendment Directions, 2026.\n"
            "(2) These Directions shall come into effect from May 1, 2027.\n"
            "(3) These Directions shall modify the Sample Master Directions, 2025 (hereinafter referred to as 'the said Directions'), in the manner as specified below:\n"
            "(1) For the proviso to paragraph 2 of the said Directions, the following shall be substituted, namely: -\n"
            "\"Provided that updated small entities are exempt.\"\n"
            "(2) Sub-paragraph (1) of paragraph 4 of the said Directions, shall be deleted.\n"
            "(3) After sub-paragraph (2) of paragraph 4 of the said Directions, the following shall be inserted, namely: -\n"
            "(2a) 'New Term' means a sample term.\n"
            "(4) In paragraph 8 of the said Directions, the sentence, \u201cAlso refer to \u2018Old Guide\u2019.\u201d shall be deleted.\n"
            "(5) Title of Chapter-II of the said Directions shall be substituted by \u2018Updated Risk Controls\u2019.\n"
            "(6) Paragraph 10-12 of the said Directions shall be deleted.\n"
            "(7) In paragraphs 14 to 16 of the said Directions, \u2018OLD\u2019 shall be replaced by \u2018NEW\u2019.\n"
            "(8) For paragraph 18 of the said Directions, the following shall be substituted, namely: -\n"
            "18. Completely rewritten paragraph eighteen.\n"
            "(9) Paragraph 19 of the said Directions shall be reviewed mysteriously by committee.\n",
        ),
    ]
    doc = parse_amendment_pages(pages, source_file="amend.html", base_id="500")
    assert doc.effective_date == date(2027, 5, 1)
    assert doc.base_title == "Sample Master Directions, 2025"
    assert doc.base_id == "500"
    assert len(doc.operations) == 9

    types = [op.op_type for op in doc.operations]
    assert types == [
        "substitute_proviso",
        "delete",
        "insert_after",
        "delete_text",
        "rename_chapter",
        "delete",
        "substitute_words",
        "substitute_node",
        "unparsed",
    ]
    assert doc.operations[3].old_text == "Also refer to \u2018Old Guide\u2019."
    assert doc.operations[4].target == "chapter:II"
    assert doc.operations[4].new_text == "Updated Risk Controls"
    assert doc.operations[5].target_ids == ("10", "11", "12")
    assert doc.operations[6].target_ids == ("14", "15", "16")
    assert doc.operations[6].old_text == "OLD" and doc.operations[6].new_text == "NEW"
    assert doc.operations[8].target == "19" and doc.operations[8].reason is not None

"""Tests for `inforce clause` CLI (reader-based), `scripts/record_clause_demo.py`, and `scripts/clause_report.py`."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from inforce.clauses import markdown_to_clause_text, parse_base_with_reader
from inforce.cli import main as cli_main
from inforce.loaders.rbi import extract_rbi_notification, paginate_text
from inforce.models import PageText
from inforce.readers.base import ModelLoadError
from inforce.readers.cached import CacheStore
from inforce.readers.simulated import FakeReader


def _load_script_module(filename: str, mod_name: str):
    import sys

    script_path = Path(__file__).resolve().parent.parent / "scripts" / filename
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fixture_pair(root: Path) -> tuple[Path, Path]:
    base_dir = root / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_html = (
        "<!DOCTYPE html><html><body><table>"
        '<tr><td align="center" class="tableheader">Sample Governance Directions, 2025</td></tr>'
        '<tr class="tablecontent2"><td>'
        "<p>REG/2025-26/001</p><p>November 10, 2025</p>"
        '<p class="head">Chapter-I Preliminary</p>'
        "<p>1. Short title of sample directions.</p>"
        "<p>2. Definitions:</p>"
        "<p>(1) 'Legacy Term' means old definition.</p>"
        "<p>(2) 'Keep Term' means retained definition.</p>"
        '<p class="head">Chapter-II Old Controls</p>'
        "<p>3. Rule with no sub-paragraphs.</p>"
        "<p>4. The OLD committee shall meet quarterly.</p>"
        "</td></tr></table></body></html>"
    )
    amend_html = (
        "<!DOCTYPE html><html><body><div id='NotificationUser'><table>"
        '<tr><td align="center" class="tableheader">Sample Governance Amendment, 2026</td></tr>'
        '<tr class="tablecontent2"><td>'
        "<p>REG/2026-27/050</p><p>December 22, 2026</p>"
        '<p><a href="BS_ViewMasDirections.aspx?id=777">Sample Governance Directions, 2025</a></p>'
        "<p>(1) These Directions shall be called Sample Governance Amendment, 2026.</p>"
        "<p>(2) These Directions shall come into effect from April 1, 2027.</p>"
        "<p>(3) These Directions shall modify Sample Governance Directions, 2025 "
        "(hereinafter referred to as 'the said Directions'), in the manner as specified below:</p>"
        "<p>(1) Sub-paragraph (1) of paragraph 2 of the said Directions shall be deleted.</p>"
        "<p>(2) After sub-paragraph (2) of paragraph 2 of the said Directions, the following shall be inserted, namely: -</p>"
        "<p>(2a) 'Fresh Term' means added definition.</p>"
        "<p>(3) Sub-paragraph (1) of paragraph 3 of the said Directions shall be deleted.</p>"
        "<p>(4) Title of Chapter-II of the said Directions shall be substituted by 'New Controls'.</p>"
        "<p>(5) In paragraph 4 of the said Directions, 'OLD' shall be replaced by 'NEW'.</p>"
        "</td></tr></table></div></body></html>"
    )
    base_path = base_dir / "md_777.html"
    amend_path = root / "rbi_70001.html"
    base_path.write_text(base_html, encoding="utf-8")
    amend_path.write_text(amend_html, encoding="utf-8")
    return base_path, amend_path


def _markdown_wrap_pages(html_path: Path) -> dict[str, str]:
    """Build realistic Patram-style fenced Markdown page reads matching rendered page IDs."""
    notif = extract_rbi_notification(html_path)
    pages = paginate_text(notif.body_text)
    out: dict[str, str] = {}
    for idx, lines in enumerate(pages, start=1):
        md_lines = [
            f"## {line}" if line.startswith("Chapter-") else line
            for line in lines
        ]
        footer = f"{notif.attribution} | Page {idx}/{len(pages)}"
        out[f"{html_path.stem}_p{idx:02d}"] = "```markdown\n" + "\n".join(md_lines) + f"\n\n---\n{footer}\n```"
    return out


def _write_recorded_cache(cache_path: Path, *html_paths: Path, reader_name: str = "patram_markdown") -> Path:
    store = CacheStore(meta={"simulated": False})
    for p in html_paths:
        for page_id, md_text in _markdown_wrap_pages(p).items():
            store.put(PageText(page_id=page_id, text=md_text, reader_name=reader_name, mode="markdown"))
    store.save(cache_path)
    return cache_path


def test_markdown_to_clause_text_strips_fences_headings_bold_and_footer() -> None:
    raw = (
        "```markdown\n"
        "## **Chapter-II** Old Controls\n"
        "> \\(1\\) **First** clause.\n"
        "---\n"
        "Source: Reserve Bank of India (www.rbi.org.in). | Page 1/2\n"
        "```"
    )
    rebuilt = markdown_to_clause_text(raw)
    assert "```" not in rebuilt
    assert "##" not in rebuilt
    assert "**" not in rebuilt
    assert "Reserve Bank of India" not in rebuilt
    assert "Chapter-II Old Controls" in rebuilt
    assert "(1) First clause." in rebuilt


def test_clause_cli_uses_recorded_patram_markdown_and_prints_reader(tmp_path: Path, capsys) -> None:
    base_path, amend_path = _write_fixture_pair(tmp_path)
    cache_path = _write_recorded_cache(tmp_path / "clause_cache.json", base_path, amend_path)
    common = ["--reader", "cache", "--cache", str(cache_path), "--cache-reader", "patram_markdown"]

    # 1. After effective date: deleted clause 2(1)
    rc = cli_main(["clause", str(base_path), str(amend_path), "--para", "2(1)", "--as-of", "2027-04-02", *common])
    assert rc == 0
    out_del = capsys.readouterr().out
    assert "Reader: cache (patram_markdown)" in out_del
    assert "Status: deleted" in out_del
    assert "md_777.html, p. 1" in out_del
    assert "rbi_70001.html, p. 1" in out_del

    # 2. Before effective date: pending change on 4 shows old text + effective date
    rc = cli_main(["clause", str(base_path), str(amend_path), "--para", "4", "--as-of", "2027-01-15", *common])
    assert rc == 0
    out_pend = capsys.readouterr().out
    assert "Reader: cache (patram_markdown)" in out_pend
    assert "Status: pending" in out_pend
    assert "OLD committee" in out_pend
    assert "2027-04-01" in out_pend

    # 3. After effective date: amended text on 4
    rc = cli_main(["clause", str(base_path), str(amend_path), "--para", "4", "--as-of", "2027-04-02", *common])
    assert rc == 0
    out_am = capsys.readouterr().out
    assert "Status: amended" in out_am
    assert "NEW committee" in out_am

    # 4. Unanchored deletion on 3(1) -> uncertain + check the original
    rc = cli_main(["clause", str(base_path), str(amend_path), "--para", "3(1)", "--as-of", "2027-04-02", *common])
    assert rc == 0
    out_unc = capsys.readouterr().out
    assert "Status: uncertain" in out_unc
    assert "check the original" in out_unc.lower()
    assert "rbi_70001.html, p. 1" in out_unc

    # 5. Inserted clause 2(2a) after effective date
    rc = cli_main(["clause", str(base_path), str(amend_path), "--para", "2(2a)", "--as-of", "2027-04-02", *common])
    assert rc == 0
    out_ins = capsys.readouterr().out
    assert "Status: inserted" in out_ins
    assert "Fresh Term" in out_ins


def test_clause_never_falls_back_to_html_text_silently(tmp_path: Path) -> None:
    base_path, amend_path = _write_fixture_pair(tmp_path)

    # 1. Empty cache -> must raise KeyError, NOT silently read HTML
    empty_cache = tmp_path / "empty_cache.json"
    CacheStore(meta={"simulated": False}).save(empty_cache)
    with pytest.raises(KeyError):
        cli_main([
            "clause", str(base_path), str(amend_path),
            "--para", "4", "--as-of", "2027-04-02",
            "--reader", "cache", "--cache", str(empty_cache),
        ])

    # 2. Reader text wins over HTML text (proving parser consumes reader output, not HTML body)
    fake = FakeReader(
        {"md_777_p01": "```markdown\n1. FROM READER ONLY.\n```"},
        name="patram_markdown",
    )
    tree, label = parse_base_with_reader(base_path, fake)
    assert label == "patram_markdown"
    assert tree.nodes["1"].text == "FROM READER ONLY."
    assert "Short title of sample directions" not in tree.nodes["1"].text

    # 3. Default reader is patram_markdown (raises ModelLoadError when model unavailable, never HTML fallback)
    with pytest.raises(ModelLoadError):
        cli_main([
            "clause", str(base_path),
            "--para", "1", "--as-of", "2027-04-02",
            "--model-id", str(tmp_path / "nonexistent_patram_dir"),
        ])


def test_record_clause_demo_script_resumable_and_enforces_page_cap(tmp_path: Path, capsys) -> None:
    base_path, amend_path = _write_fixture_pair(tmp_path)
    mod = _load_script_module("record_clause_demo.py", "record_clause_demo_mod")

    page_map = {}
    page_map.update(_markdown_wrap_pages(base_path))
    page_map.update(_markdown_wrap_pages(amend_path))
    fake_reader = FakeReader(page_map, name="patram_markdown")

    cache_path = tmp_path / "clause_demo_cache.json"
    render_dir = tmp_path / "rendered"

    # Page cap enforcement
    with pytest.raises(ValueError, match="exceeds --max-pages"):
        mod.record_clause_demo_pages(
            [base_path, amend_path],
            [fake_reader],
            render_dir=render_dir,
            cache_path=cache_path,
            max_pages=1,
        )

    # First run records all pages
    s1 = mod.record_clause_demo_pages(
        [base_path, amend_path],
        [fake_reader],
        render_dir=render_dir,
        cache_path=cache_path,
        max_pages=60,
    )
    assert s1["total_pages"] == 2
    assert s1["recorded"] == 2
    assert s1["skipped"] == 0
    assert s1["errors"] == 0

    # Second run resumes and skips all pages
    s2 = mod.record_clause_demo_pages(
        [base_path, amend_path],
        [fake_reader],
        render_dir=render_dir,
        cache_path=cache_path,
        max_pages=60,
    )
    assert s2["recorded"] == 0
    assert s2["skipped"] == 2

    # Recorded cache replays directly through `inforce clause --reader cache`
    rc = cli_main([
        "clause", str(base_path), str(amend_path),
        "--para", "4", "--as-of", "2027-04-02",
        "--reader", "cache", "--cache", str(cache_path),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Reader: cache (patram_markdown)" in out
    assert "NEW committee" in out

    # Verify default CLI args target Kaggle T4x2 (device_map=auto, dtype=float16, max_pages=60)
    args = mod.parse_args([])
    assert args.device_map == "auto"
    assert args.dtype == "float16"
    assert args.max_pages == 60


def test_clause_report_independent_counter_and_summary(tmp_path: Path) -> None:
    _, amend_path = _write_fixture_pair(tmp_path)
    mod = _load_script_module("clause_report.py", "clause_report_mod")

    ind = mod.count_amendment_list_items_independent(amend_path)
    assert ind == 5

    rep = mod.evaluate_pair(amend_path, tmp_path)
    assert rep.independent_items == 5
    assert rep.ops_found == 5
    assert rep.missed == 0
    assert rep.applied == 4
    assert rep.unapplied == 1
    assert rep.unapplied_details[0][0] == 3
    assert "3(1)" in rep.unapplied_details[0][3]

    rendered = mod.format_report([rep])
    assert "rbi_70001.html | md_777.html" in rendered
    assert "Unapplied (1):" in rendered

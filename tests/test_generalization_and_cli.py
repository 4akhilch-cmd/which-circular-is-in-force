"""Tests for PatramAnswerer default, eval comparison column, ingest/ask CLI, and RBI HTML loader."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from inforce.answer import (
    CachedPatramAnswerer,
    ExtractiveBaselineAnswerer,
    PatramAnswerer,
    SteppedPatramAnswerer,
    default_answerer,
    make_answer_cache_key,
)
from inforce.cli import format_ask_output
from inforce.eval.runner import format_markdown_table, run_single_config
from inforce.loaders.rbi import RBI_ATTRIBUTION, extract_rbi_notification, render_document_pages
from inforce.models import PageText, Question
from inforce.pipeline import ask_index, ingest_folder
from inforce.readers.cached import CacheStore
from inforce.readers.simulated import FakeReader


def test_default_answerer_and_extractive_baseline_naming() -> None:
    ans = default_answerer()
    assert isinstance(ans, SteppedPatramAnswerer)
    assert isinstance(ans.model, PatramAnswerer)
    assert ans.name == "patram_steps"

    baseline = ExtractiveBaselineAnswerer()
    assert baseline.name == "extractive_cpu_baseline"


def test_eval_table_compares_extractive_baseline_vs_recorded_patram_answerer(tmp_path: Path) -> None:
    corpus = {
        "circulars": [{"circular_no": "DOC/2025/POL/001", "page_ids": ["p1"]}],
        "pages": [{"page_id": "p1", "page_num": 1, "image_path": "p1.png"}],
    }
    store = CacheStore()
    store.put(
        PageText(
            page_id="p1",
            reader_name="fake_reader",
            text=(
                "Ref. No.: DOC/2025/POL/001\n"
                "Date: 2025-05-01\n"
                "Subject: Remote Work Policy\n"
                "Core collaboration hours: 10:00 to 15:00 UTC."
            ),
        )
    )
    q1 = Question("q1", "What are the core collaboration hours?", "current", "10:00 to 15:00 UTC", "DOC/2025/POL/001", 1)
    q2 = Question("q2", "What is the submarine parking stipend?", "not_found", "not found", None, None)

    # Without recorded Patram answers -> column displays "not recorded"
    row_no_patram, _, _ = run_single_config(
        corpus, tmp_path, [q1, q2], store, "fake_reader", "page", True
    )
    assert row_no_patram.patram_answer_acc is None
    md_no = format_markdown_table([row_no_patram])
    assert "Extractive Baseline Acc" in md_no
    assert "Patram Answerer Acc" in md_no
    assert "not recorded" in md_no

    # With recorded Patram answers -> column computes Patram accuracy with 95% CI
    tag = "fake_reader|page|on"
    store.put_answer(
        "patram_vlm",
        make_answer_cache_key(q1.question, "p1", config_tag=tag),
        {"raw_answer": "10:00 to 15:00 UTC [DOC/2025/POL/001, p. 1]", "is_not_found": False},
    )
    store.put_answer(
        "patram_vlm",
        make_answer_cache_key(q2.question, "p1", config_tag=tag),
        {"raw_answer": "not found", "is_not_found": True},
    )
    row_with_patram, _, _ = run_single_config(
        corpus, tmp_path, [q1, q2], store, "fake_reader", "page", True
    )
    assert row_with_patram.patram_answer_acc is not None
    assert row_with_patram.patram_answer_acc.successes == 2
    assert row_with_patram.patram_answer_acc.total == 2
    md_yes = format_markdown_table([row_with_patram])
    assert "100.0%" in md_yes


def test_ingest_folder_and_ask_reports_citations_and_newer_replacement(tmp_path: Path) -> None:
    docs_dir = tmp_path / "user_docs"
    docs_dir.mkdir()
    img1 = docs_dir / "policy_v1.png"
    img2 = docs_dir / "policy_v2.png"
    Image.new("RGB", (640, 820), color=(255, 255, 255)).save(img1)
    Image.new("RGB", (640, 820), color=(255, 255, 255)).save(img2)

    fake_reader = FakeReader(
        {
            "policy_v1_p01": (
                "Ref. No.: ACME/2022/POL/001\n"
                "Date: 2022-03-01\n"
                "Subject: Travel Reimbursement\n"
                "Daily meal allowance: USD 45."
            ),
            "policy_v2_p01": (
                "Ref. No.: ACME/2025/POL/002\n"
                "Date: 2025-01-15\n"
                "Subject: Travel Reimbursement\n"
                "Issued in supersession of ACME/2022/POL/001.\n"
                "Daily meal allowance: USD 65."
            ),
        },
        name="fake_test_reader",
    )
    index_path = tmp_path / "idx.json"
    payload = ingest_folder(docs_dir, reader=fake_reader, index_path=index_path)
    assert payload["meta"]["num_documents"] == 2
    assert payload["meta"]["num_pages"] == 2

    # 1. Latest question -> cites v2 and reports NO newer replacement
    res_now = ask_index(
        "What is the daily meal allowance?",
        index_path=index_path,
        answerer=ExtractiveBaselineAnswerer(),
    )
    assert "USD 65" in res_now["answer"]
    assert res_now["cited_document"] == "ACME/2025/POL/002"
    assert res_now["cited_page"] == 1
    assert res_now["replaced_by_newer"] is False
    txt_now = format_ask_output(res_now)
    assert "ACME/2025/POL/002" in txt_now
    assert "No (in force" in txt_now

    # 2. Historical as-of query -> cites v1 AND reports YES replaced by v2
    res_old = ask_index(
        "As of 2023-06-01, what is the daily meal allowance?",
        index_path=index_path,
        answerer=ExtractiveBaselineAnswerer(),
    )
    assert "USD 45" in res_old["answer"]
    assert res_old["cited_document"] == "ACME/2022/POL/001"
    assert res_old["replaced_by_newer"] is True
    assert any(d["circular_no"] == "ACME/2025/POL/002" for d in res_old["newer_documents"])
    txt_old = format_ask_output(res_old)
    assert "YES" in txt_old and "ACME/2025/POL/002" in txt_old

    # 3. Cached PatramAnswerer replay on the ingested index
    ans_store = CacheStore()
    ans_store.put_answer(
        "patram_vlm",
        make_answer_cache_key("What is the daily meal allowance?", "policy_v2_p01"),
        {"raw_answer": "The daily meal allowance is USD 65 [ACME/2025/POL/002, p. 1].", "is_not_found": False},
    )
    res_patram = ask_index(
        "What is the daily meal allowance?",
        index_path=index_path,
        answerer=CachedPatramAnswerer(ans_store),
    )
    assert res_patram["answerer"] == "patram_vlm"
    assert "USD 65" in res_patram["answer"]


def test_rbi_html_loader_isolates_body_renders_png_and_detects_refs(tmp_path: Path) -> None:
    sample_html = """<!DOCTYPE html>
<html><head><title>Notifications | RBI</title><script>var ignore = "supersedes XYZ";</script></head>
<body>
<nav>Home > Notifications > Archive 2026</nav>
<div id="NotificationUser">
  <table class="tablebg">
    <tr><td align="center" class="tableheader"><b>Sample Bank Governance Amendment Directions, 2026</b></td></tr>
    <tr class="tablecontent2"><td>
      <table class="td"><tr><td>
        <p>RBI/DOR/2026-27/999<br>DOR.GOV.No.10/01.02.003/2026-27</p>
        <p align="right">December 22, 2026</p>
        <p>(1) These Directions shall modify the Reserve Bank of India (Sample Banks - Governance) Directions, 2025.</p>
        <p>(2) Circular RBI/DOR/2020-21/012 is hereby repealed.</p>
        <div><img src="https://example.invalid/fig1.jpg" alt="Risk Matrix"></div>
      </td></tr></table>
    </td></tr>
  </table>
</div>
<div class="archives">2026 January February March</div>
<footer>Copyright Footer Should Not Appear</footer>
</body></html>"""

    html_file = tmp_path / "rbi_99999.html"
    html_file.write_text(sample_html, encoding="utf-8")

    notif = extract_rbi_notification(html_file)
    assert notif.circular_no == "RBI/DOR/2026-27/999"
    assert notif.issue_date == "2026-12-22"
    assert notif.attribution == RBI_ATTRIBUTION
    assert "Copyright Footer" not in notif.body_text
    assert "Archive 2026" not in notif.body_text
    assert "var ignore" not in notif.body_text
    assert "[Figure: Risk Matrix]" in notif.body_text

    ref_set = set(notif.references)
    assert ("amends", "Reserve Bank of India (Sample Banks - Governance) Directions, 2025") in ref_set
    assert ("repeals", "RBI/DOR/2020-21/012") in ref_set

    rendered = render_document_pages(notif.body_text, tmp_path / "rendered", "rbi_99999", notif.attribution)
    assert len(rendered) == 1
    assert rendered[0].exists()
    with Image.open(rendered[0]) as img:
        assert img.size == (900, 1200)


def test_unreadable_pdf_is_skipped_and_hindi_question_finds_english_page(tmp_path: Path) -> None:
    folder = tmp_path / "my docs"
    folder.mkdir()
    (folder / "broken file.pdf").write_bytes(b"not a pdf")
    page = folder / "rules_p1.png"
    Image.new("RGB", (40, 40), "white").save(page)
    text = "# Liquidity rules\n\nThe minimum liquidity coverage ratio is 100 per cent."
    index = tmp_path / "index.json"

    ingest_folder(folder, FakeReader({"rules_p01": text}), index)
    res = ask_index("न्यूनतम तरलता कवरेज अनुपात क्या है?", index, answerer=ExtractiveBaselineAnswerer())
    assert res["cited_page"] == 1
    assert "100" in res["answer"]

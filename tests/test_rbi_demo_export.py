"""Focused tests for scripts/export_rbi_demo.py, demo/index.html RBI section, and build_site RBI copy."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from inforce.models import PageText  # noqa: E402
from inforce.readers.cached import CacheStore  # noqa: E402
from scripts.build_site import _copy_optional_rbi_demo  # noqa: E402
from scripts.export_rbi_demo import CARDS, export_rbi_demo, main  # noqa: E402


def _make_jpg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (40, 40), color=240).save(path, format="JPEG")


def _parse_rbi_js(js_path: Path) -> dict:
    raw = js_path.read_text(encoding="utf-8").strip()
    prefix = "window.RBI_DEMO = "
    assert raw.startswith(prefix)
    assert raw.endswith(";")
    return json.loads(raw[len(prefix) : -1])


def _build_fake_scans_and_cache(tmp_path: Path) -> tuple[Path, Path]:
    scans_dir = tmp_path / "rbi_scans"
    pages_by_doc: dict[str, list[str]] = {
        "md_12960": [
            (
                "# Reserve Bank of India\n"
                "RBI/2025-26/100\n"
                "Master Direction on NBFC Governance\n"
                "Chapter I - Risk\n"
                "9. Every NBFC shall maintain a Risk Management Committee.\n"
                "11. Every NBFC shall keep board minutes.\n"
            ),
            (
                "19. A large NBFC with asset size above Rs 5000 crore shall appoint a Chief Risk Officer.\n"
            ),
            (
                "99. Unused filler page that should not be copied to assets.\n"
            ),
        ],
        "rbi_13803": [
            (
                "# Reserve Bank of India\n"
                "RBI/2026-27/200\n"
                "Dated: December 22, 2026\n"
                "These Directions shall come into force with effect from April 1, 2027.\n"
                "The principal Directions shall be amended as specified below:\n"
                "(1) In paragraph 19, for the words \"Rs 5000 crore\", the words \"Rs 10000 crore\" shall be substituted.\n"
                "(2) After paragraph 11, the following paragraph shall be inserted, namely:\n"
                "\"11A. Every NBFC shall set up an independent compliance and internal audit function.\"\n"
            ),
            (
                "(3) In paragraph 9, for the words \"nonexistent phrase\", the words \"updated phrase\" shall be substituted.\n"
            ),
            (
                "Unused trailing amendment page.\n"
            ),
        ],
        "md_13032": [
            (
                "# Reserve Bank of India\n"
                "RBI/2025-26/101\n"
                "Master Direction on Urban Co-operative Banks\n"
                "Chapter I - Governance\n"
                "16. Tier 3 and Tier 4 urban co-operative banks shall form a Risk Management Committee.\n"
            ),
            (
                "20. Unused UCB page.\n"
            ),
        ],
        "rbi_13801": [
            (
                "# Reserve Bank of India\n"
                "RBI/2026-27/201\n"
                "Dated: December 22, 2026\n"
                "These Directions shall come into force with effect from April 1, 2027.\n"
                "The principal Directions shall be amended as specified below:\n"
                "(1) Paragraph 16 shall be deleted.\n"
            ),
            (
                "Unused UCB amendment page.\n"
            ),
        ],
    }

    store = CacheStore(meta={"simulated": False})
    for doc_id, page_texts in pages_by_doc.items():
        for idx, text in enumerate(page_texts, start=1):
            img_path = scans_dir / doc_id / f"{doc_id}_p{idx:02d}.jpg"
            _make_jpg(img_path)
            store.put(
                PageText(
                    page_id=img_path.stem,
                    text=text,
                    reader_name="patram_markdown",
                    mode="markdown",
                )
            )

    cache_path = tmp_path / "rbi_scan_cache.json"
    store.save(cache_path)
    return scans_dir, cache_path


def test_missing_cache_stops_with_clear_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing_cache = tmp_path / "does_not_exist.json"
    out_dir = tmp_path / "demo"

    with pytest.raises(FileNotFoundError, match="RBI scan cache not found"):
        export_rbi_demo(scans_dir=tmp_path / "scans", cache_path=missing_cache, out_dir=out_dir)

    rc = main(["--scans-dir", str(tmp_path / "scans"), "--cache", str(missing_cache), "--out-dir", str(out_dir)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "RBI scan cache not found" in err
    assert not (out_dir / "rbi.js").exists()


def test_export_rbi_demo_with_fake_cache(tmp_path: Path) -> None:
    scans_dir, cache_path = _build_fake_scans_and_cache(tmp_path)
    out_dir = tmp_path / "demo"

    js_path = export_rbi_demo(scans_dir=scans_dir, cache_path=cache_path, out_dir=out_dir)
    assert js_path == out_dir / "rbi.js"
    assert "\u2014" not in js_path.read_text(encoding="utf-8")

    payload = _parse_rbi_js(js_path)
    assert payload["dates"] == ["2026-12-28", "2027-04-01"]
    assert len(payload["cards"]) == len(CARDS)

    by_id = {c["id"]: c for c in payload["cards"]}

    # Card 1: para 19 changed on 1 April 2027
    c19 = by_id["nbfc-cro-19"]
    assert c19["dates"]["2026-12-28"]["status"] == "in_force"
    assert "Rs 5000 crore" in c19["dates"]["2026-12-28"]["text"]
    assert c19["dates"]["2027-04-01"]["status"] == "changed"
    assert "Rs 10000 crore" in c19["dates"]["2027-04-01"]["text"]
    assert c19["base_image"] == "assets/rbi/md_12960_p02.jpg"
    assert c19["amendment_image"] == "assets/rbi/rbi_13803_p01.jpg"

    # Card 2: para 16 removed on 1 April 2027
    c16 = by_id["ucb-rmc-16"]
    assert c16["dates"]["2026-12-28"]["status"] == "in_force"
    assert c16["dates"]["2027-04-01"]["status"] == "removed"

    # Card 3: para 11A not yet in force today, new on 1 April 2027
    c11a = by_id["nbfc-compliance-11a"]
    assert c11a["dates"]["2026-12-28"]["status"] == "not_yet_in_force"
    assert c11a["dates"]["2027-04-01"]["status"] == "new"
    assert "compliance and internal audit" in c11a["dates"]["2027-04-01"]["text"]

    # Card 4: para 9 unapplied amendment -> check_original on 1 April 2027
    c9 = by_id["nbfc-risk-committee-9"]
    assert c9["dates"]["2026-12-28"]["status"] == "in_force"
    assert c9["dates"]["2027-04-01"]["status"] == "check_original"
    assert "check the original" in c9["dates"]["2027-04-01"]["text"].lower()

    # Only cited pages were copied to demo/assets/rbi/
    copied = {p.name for p in (out_dir / "assets" / "rbi").iterdir()}
    assert copied == {
        "md_12960_p01.jpg",
        "md_12960_p02.jpg",
        "rbi_13803_p01.jpg",
        "rbi_13803_p02.jpg",
        "md_13032_p01.jpg",
        "rbi_13801_p01.jpg",
    }
    assert "md_12960_p03.jpg" not in copied
    assert "rbi_13803_p03.jpg" not in copied
    assert "md_13032_p02.jpg" not in copied
    assert "rbi_13801_p02.jpg" not in copied


def test_build_site_copies_optional_rbi_demo(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    out_dir = tmp_path / "site"
    demo_dir.mkdir()
    out_dir.mkdir()

    # When absent, does nothing and does not error
    _copy_optional_rbi_demo(demo_dir, out_dir)
    assert not (out_dir / "rbi.js").exists()
    assert not (out_dir / "assets" / "rbi").exists()

    # When present, copies rbi.js and assets/rbi/
    (demo_dir / "rbi.js").write_text("window.RBI_DEMO = {};\n", encoding="utf-8")
    _make_jpg(demo_dir / "assets" / "rbi" / "md_12960_p01.jpg")
    _copy_optional_rbi_demo(demo_dir, out_dir)
    assert (out_dir / "rbi.js").is_file()
    assert (out_dir / "assets" / "rbi" / "md_12960_p01.jpg").is_file()


def test_demo_html_rbi_section_structure() -> None:
    html = (REPO_ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    assert 'id="rbi-demo-panel"' in html
    assert "Real RBI rules: published, but not yet in force" in html
    assert "RBI issued these changes on 22 December 2026. They start on 1 April 2027, so today's answer is still the old wording." in html
    assert "Today (28 Dec 2026)" in html
    assert "From 1 April 2027" in html
    assert "Words from rbi.org.in, unaltered. We printed them onto pages and added scanner wear, then Patram 1.5 read the images. Not legal advice." in html
    for badge in ("IN FORCE", "CHANGED", "REMOVED", "NOT YET IN FORCE", "NEW", "CHECK THE ORIGINAL"):
        assert badge in html

    # Placed right after ask box and answer area, before cited page
    ask_pos = html.index('id="ask-panel"')
    answer_pos = html.index('id="ours-card"')
    rbi_pos = html.index('id="rbi-demo-panel"')
    cited_pos = html.index('id="page-heading"')
    assert ask_pos < answer_pos < rbi_pos < cited_pos

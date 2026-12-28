"""Export real RBI clause demo data to demo/rbi.js and copy cited scan pages."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from inforce.clauses import apply_amendments, query_clause  # noqa: E402
from inforce.clauses.models import AmendmentDoc, ClauseQueryResult, DocumentTree  # noqa: E402
from inforce.clauses.reader_bridge import (  # noqa: E402
    parse_amendment_with_reader,
    parse_base_with_reader,
    render_clause_document_pages,
)
from inforce.readers.cached import CachedReader, CacheStore  # noqa: E402

DEFAULT_SCANS_DIR = REPO_ROOT / "data" / "rbi_scans"
DEFAULT_CACHE_PATH = REPO_ROOT / "cache" / "rbi_scan_cache.json"
DEFAULT_OUT_DIR = REPO_ROOT / "demo"
DEFAULT_READER = "patram_markdown"

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

DATES: tuple[str, str] = ("2026-12-28", "2027-04-01")

PAIRS: dict[str, dict[str, str]] = {
    "12960/13803": {
        "base": "md_12960",
        "amendment": "rbi_13803",
        "label": "Non-banking finance companies",
    },
    "13032/13801": {
        "base": "md_13032",
        "amendment": "rbi_13801",
        "label": "Urban co-operative banks",
    },
}

CARDS: list[dict[str, str]] = [
    {
        "id": "nbfc-cro-19",
        "question": "Which rule makes a large NBFC appoint a Chief Risk Officer?",
        "pair": "12960/13803",
        "paragraph": "19",
        "moves_to": "18B",
    },
    {
        "id": "ucb-rmc-16",
        "question": "Which co-operative banks need a Risk Management Committee?",
        "pair": "13032/13801",
        "paragraph": "16",
    },
    {
        "id": "nbfc-compliance-11a",
        "question": "Must an NBFC set up a compliance and internal audit function?",
        "pair": "12960/13803",
        "paragraph": "11A",
    },
    {
        "id": "nbfc-risk-committee-9",
        "question": "What does paragraph 9 say about the risk committee?",
        "pair": "12960/13803",
        "paragraph": "9",
    },
]


def _clean_text(text: str) -> str:
    """Remove em dashes and write dates in words so on-screen text stays plain."""
    plain = text.replace("\u2014", " - ").replace("  -  ", " - ").strip()
    return _ISO_DATE_RE.sub(lambda m: _date_in_words(m.group(0)), plain)


def _date_in_words(iso_date: str) -> str:
    day = date.fromisoformat(iso_date)
    return f"{day.day} {day:%B %Y}"


def _query_card(applied: Any, spec: dict[str, str]) -> tuple[ClauseQueryResult, str]:
    """Answer a card; if its paragraph was deleted, follow the rule to its new paragraph."""
    result = query_clause(applied, spec["paragraph"])
    new_para = spec.get("moves_to")
    if result.status != "deleted" or not new_para:
        return result, result.note
    moved = query_clause(applied, new_para)
    if moved.status != "inserted":
        return result, result.note
    return moved, f"Paragraph {spec['paragraph']} is deleted. New paragraph {new_para} takes its place."


def _status_code(result: ClauseQueryResult) -> str:
    """Map ClauseQueryResult.status to the demo status code."""
    st = result.status
    if st == "unchanged":
        return "in_force"
    if st == "amended":
        return "changed"
    if st == "deleted":
        return "removed"
    if st == "inserted":
        return "new"
    if st == "pending":
        return "in_force" if result.base_citation is not None else "not_yet_in_force"
    return "check_original"


def _doc_display_name(doc: DocumentTree | AmendmentDoc, fallback_id: str) -> str:
    if doc.circular_no:
        return doc.circular_no
    if isinstance(doc, DocumentTree) and doc.title:
        return doc.title
    return fallback_id


def _copy_page_image(
    img_paths: list[Path],
    page_num: int | None,
    assets_rbi_dir: Path,
) -> str | None:
    if page_num is None or page_num < 1 or page_num > len(img_paths):
        return None
    src = img_paths[page_num - 1]
    assets_rbi_dir.mkdir(parents=True, exist_ok=True)
    dst = assets_rbi_dir / src.name
    shutil.copy2(src, dst)
    return f"assets/rbi/{src.name}"


def _find_missing_cache_pages(
    store: CacheStore,
    reader_name: str,
    doc_images: dict[str, list[Path]],
) -> list[str]:
    missing: list[str] = []
    for img_paths in doc_images.values():
        for img_path in img_paths:
            if not store.has(reader_name, img_path.stem) and not store.has(
                reader_name, str(img_path.as_posix())
            ):
                missing.append(img_path.stem)
    return missing


def _load_scores(scores_path: Path) -> list[dict[str, Any]]:
    """Return one summary row per reader that finished every document, best first."""
    if not scores_path.is_file():
        return []
    report = json.loads(scores_path.read_text(encoding="utf-8"))
    most_docs = max((len(data["documents"]) for data in report.values()), default=0)
    summary = []
    for label, data in report.items():
        rows = list(data["documents"].values())
        if not rows or len(rows) < most_docs:
            continue
        summary.append(
            {
                "reader": label,
                "paragraphs": sum(r["correct"] + r["flagged"] + r["wrong"] for r in rows),
                "correct": sum(r["correct"] for r in rows),
                "words_pct": round(100 * sum(r["words_read"] for r in rows) / sum(r["words"] for r in rows), 1),
            }
        )
    return summary if len(summary) > 1 else []


def export_rbi_demo(
    *,
    scans_dir: str | Path = DEFAULT_SCANS_DIR,
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    reader_name: str = DEFAULT_READER,
    scores_path: str | Path = REPO_ROOT / "results" / "rbi_scans.json",
    cards: list[dict[str, str]] | None = None,
) -> Path:
    """Parse real RBI scan pairs from cache and write demo/rbi.js + cited page images."""
    scans_root = Path(scans_dir)
    cache_file = Path(cache_path)
    demo_dir = Path(out_dir)
    card_specs = list(cards) if cards is not None else list(CARDS)

    if not cache_file.is_file():
        raise FileNotFoundError(
            f"RBI scan cache not found: {cache_file}. "
            "Record the RBI scans on a GPU first, then re-run scripts/export_rbi_demo.py."
        )

    store = CacheStore.load(cache_file)
    if store.meta.get("simulated"):
        raise ValueError(
            f"Cache {cache_file} is marked simulated. "
            "Refusing to export simulated readings into demo/."
        )

    needed_pairs = sorted({card["pair"] for card in card_specs})
    doc_images: dict[str, list[Path]] = {}
    for pair_key in needed_pairs:
        if pair_key not in PAIRS:
            raise ValueError(f"Unknown pair key: {pair_key!r}")
        spec = PAIRS[pair_key]
        for doc_id in (spec["base"], spec["amendment"]):
            if doc_id in doc_images:
                continue
            doc_dir = scans_root / doc_id
            if not doc_dir.is_dir():
                raise FileNotFoundError(
                    f"RBI scan folder not found: {doc_dir}. "
                    "Render the scan pages first before exporting."
                )
            imgs, _ = render_clause_document_pages(doc_dir, out_dir=doc_dir)
            doc_images[doc_id] = imgs

    missing_pages = _find_missing_cache_pages(store, reader_name, doc_images)
    if missing_pages:
        preview = ", ".join(missing_pages[:5])
        extra = f" (+{len(missing_pages) - 5} more)" if len(missing_pages) > 5 else ""
        raise KeyError(
            f"Cache {cache_file} is missing {len(missing_pages)} page(s) for reader "
            f"'{reader_name}': {preview}{extra}. Finish recording the RBI scans first."
        )

    reader = CachedReader(store, reader_name=reader_name)

    parsed_pairs: dict[str, tuple[DocumentTree, AmendmentDoc]] = {}
    applied_by_pair: dict[str, dict[str, Any]] = {}
    for pair_key in needed_pairs:
        spec = PAIRS[pair_key]
        base_tree, _ = parse_base_with_reader(scans_root / spec["base"], reader)
        amend_doc, _ = parse_amendment_with_reader(scans_root / spec["amendment"], reader)
        parsed_pairs[pair_key] = (base_tree, amend_doc)
        applied_by_pair[pair_key] = {
            iso_date: apply_amendments(base_tree, [amend_doc], date.fromisoformat(iso_date))
            for iso_date in DATES
        }

    assets_rbi_dir = demo_dir / "assets" / "rbi"
    exported_cards: list[dict[str, Any]] = []

    for spec in card_specs:
        pair_key = spec["pair"]
        pair_info = PAIRS[pair_key]
        base_id = pair_info["base"]
        amend_id = pair_info["amendment"]
        base_tree, amend_doc = parsed_pairs[pair_key]
        base_name = _doc_display_name(base_tree, base_id)
        amend_name = _doc_display_name(amend_doc, amend_id)

        date_entries: dict[str, dict[str, Any]] = {}
        card_base_page: int | None = None
        card_amend_page: int | None = None

        for iso_date in DATES:
            applied = applied_by_pair[pair_key][iso_date]
            res, note = _query_card(applied, spec)
            status = _status_code(res)

            base_page = res.base_citation.page if res.base_citation is not None else None
            amend_page = (
                res.amendment_citations[0].page
                if res.amendment_citations
                else (res.pending_changes[0].citation.page if res.pending_changes else None)
            )
            if base_page is not None and card_base_page is None:
                card_base_page = base_page
            if amend_page is not None and card_amend_page is None:
                card_amend_page = amend_page

            base_img = _copy_page_image(doc_images[base_id], base_page, assets_rbi_dir)
            amend_img = _copy_page_image(doc_images[amend_id], amend_page, assets_rbi_dir)

            if status == "in_force" and base_page is not None:
                source_doc = base_name
                source_page = base_page
                active_img = base_img
            elif amend_page is not None:
                source_doc = amend_name
                source_page = amend_page
                active_img = amend_img
            else:
                source_doc = base_name
                source_page = base_page
                active_img = base_img

            text = res.text
            if status == "check_original":
                text = "We could not apply this change automatically. Check the original page."
                note = ""

            date_entries[iso_date] = {
                "status": status,
                "text": _clean_text(text),
                "source_doc": source_doc,
                "source_page": source_page,
                "note": _clean_text(note),
                "base_page": base_page,
                "amendment_page": amend_page,
                "base_image": base_img,
                "amendment_image": amend_img,
                "image": active_img,
            }

        card_base_img = _copy_page_image(doc_images[base_id], card_base_page, assets_rbi_dir)
        card_amend_img = _copy_page_image(doc_images[amend_id], card_amend_page, assets_rbi_dir)

        exported_cards.append(
            {
                "id": spec["id"],
                "question": spec["question"],
                "pair": pair_key,
                "pair_label": pair_info["label"],
                "paragraph": spec["paragraph"],
                "base_doc": base_name,
                "amendment_doc": amend_name,
                "base_page": card_base_page,
                "amendment_page": card_amend_page,
                "base_image": card_base_img,
                "amendment_image": card_amend_img,
                "dates": date_entries,
            }
        )

    payload: dict[str, Any] = {
        "dates": list(DATES),
        "reader": reader_name,
        "cards": exported_cards,
        "scores": _load_scores(Path(scores_path)),
    }

    demo_dir.mkdir(parents=True, exist_ok=True)
    js_path = demo_dir / "rbi.js"
    js_text = "window.RBI_DEMO = " + json.dumps(payload, indent=2, ensure_ascii=False) + ";\n"
    js_path.write_text(js_text, encoding="utf-8")
    return js_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export real RBI clause demo data to demo/rbi.js."
    )
    parser.add_argument(
        "--scans-dir",
        type=Path,
        default=DEFAULT_SCANS_DIR,
        help="Folder containing RBI scan subfolders (default: data/rbi_scans).",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE_PATH,
        help="CacheStore JSON with recorded Patram reads (default: cache/rbi_scan_cache.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output demo directory (default: demo/).",
    )
    parser.add_argument(
        "--reader",
        type=str,
        default=DEFAULT_READER,
        help="Reader name in the cache (default: patram_markdown).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        js_path = export_rbi_demo(
            scans_dir=args.scans_dir,
            cache_path=args.cache,
            out_dir=args.out_dir,
            reader_name=args.reader,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Cannot export RBI demo: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {js_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

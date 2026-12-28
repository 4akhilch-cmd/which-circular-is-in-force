"""Score clause answers from scanned RBI pages against the same answers from RBI's own text.

Five amendments issued by RBI on 22 December 2026, each with the Directions it changes.
For every paragraph an amendment touches we ask for the wording once the change is in force:

- correct: same status, same numbers, and at least 98% the same words
- flagged: the tool says "check the original"
- wrong:   anything else

    python scripts/score_rbi_scans.py            # uses cache/rbi_expected.json, no RBI files needed
    python scripts/score_rbi_scans.py --rebuild  # rebuilds the expected answers from data/rbi_probe
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inforce.clauses import (  # noqa: E402
    AmendmentDoc,
    DocumentTree,
    apply_amendments,
    markdown_to_clause_text,
    pages_to_clause_blocks,
    parse_amendment_blocks,
    parse_amendment_html,
    parse_base_blocks,
    parse_base_html,
    query_clause,
)
from inforce.readers.cached import CacheStore  # noqa: E402

PAIRS = (
    ("rbi_13801", "md_13032", "Urban co-operative banks"),
    ("rbi_13802", "md_13006", "Rural co-operative banks"),
    ("rbi_13803", "md_12960", "Non-banking finance companies"),
    ("rbi_13804", "md_12926", "Credit information companies"),
    ("rbi_13805", "md_12930", "Asset reconstruction companies"),
)
READERS = (("patram_markdown", "Patram 1.5"), ("tesseract", "Tesseract"))
IN_FORCE = date(2027, 7, 1)
CACHE = ROOT / "cache" / "rbi_scan_cache.json"
EXPECTED = ROOT / "cache" / "rbi_expected.json"
OUT = ROOT / "results" / "rbi_scans"
SOURCE = "Reserve Bank of India, rbi.org.in. Words reproduced unaltered."


def answers(base: DocumentTree, amendment: AmendmentDoc, paragraphs: list[str]) -> dict[str, dict[str, str]]:
    """Return the status and wording of each paragraph once the amendment is in force."""
    applied = apply_amendments(base, [amendment], IN_FORCE)
    result = {}
    for para in paragraphs:
        found = query_clause(applied, para)
        result[para] = {"status": found.status, "text": found.text}
    return result


def touched_paragraphs(amendment: AmendmentDoc) -> list[str]:
    """List every paragraph the amendment changes, removes or adds."""
    seen: list[str] = []
    for op in amendment.operations:
        targets = list(op.target_ids or (op.target,))
        if op.op_type.startswith("insert"):
            targets = [m.group(1) for _, text, _ in op.inserted_blocks if (m := re.match(r'^["“]?(\d+[A-Z])\.', text))]
        seen += [t for t in targets if t and t not in seen]
    return seen


def build_expected() -> dict[str, object]:
    """Work out the expected answers from RBI's own web text."""
    docs = {}
    for amend_id, base_id, name in PAIRS:
        base = parse_base_html(ROOT / "data" / "rbi_probe" / "base" / f"{base_id}.html")
        amendment = parse_amendment_html(ROOT / "data" / "rbi_probe" / f"{amend_id}.html")
        found = answers(base, amendment, touched_paragraphs(amendment))
        docs[amend_id] = {"name": name, "base": base_id, "paragraphs": {
            para: value for para, value in found.items() if value["status"] != "uncertain"
        }}
    return {"source": SOURCE, "in_force": IN_FORCE.isoformat(), "documents": docs}


def read_pages(store: CacheStore, reader: str, doc_id: str) -> list[tuple[int, str]] | None:
    """Return the cached page readings of one document, or None if any page is missing."""
    manifest = {p.stem for p in (ROOT / "data" / "rbi_scans" / doc_id).glob("*.jpg")}
    cached = {pid for pid in store.records.get(reader, {}) if pid.startswith(doc_id + "_p")}
    if not cached or manifest - cached:
        return None
    return [(n, markdown_to_clause_text(store.get(reader, pid).text)) for n, pid in enumerate(sorted(cached), 1)]


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9₹]+", " ", text.lower()).strip()


def grade(expected: dict[str, str], got: dict[str, str]) -> str:
    """Grade one answer as correct, flagged or wrong."""
    if got["status"] == "uncertain":
        return "flagged"
    want_text, got_text = _norm(expected["text"]), _norm(got["text"])
    same_numbers = re.findall(r"\d+", want_text) == re.findall(r"\d+", got_text)
    close = SequenceMatcher(None, want_text, got_text, autojunk=False).ratio() >= 0.98
    return "correct" if got["status"] == expected["status"] and same_numbers and close else "wrong"


def reading_counts(paragraphs: dict[str, dict[str, str]], pages: list[tuple[int, str]]) -> dict[str, int]:
    """Compare raw readings with the new RBI paragraphs, without using our amendment parser."""
    new_texts = [_norm(p["text"]) for p in paragraphs.values() if p["status"] == "inserted"]
    read_text = _norm(" ".join(text for _, text in pages))
    squashed = read_text.replace(" ", "")
    want_words = Counter(" ".join(new_texts).split())
    found_words = want_words & Counter(read_text.split())
    return {
        "new_paragraphs": len(new_texts),
        "word_for_word": sum(text.replace(" ", "") in squashed for text in new_texts),
        "words": want_words.total(),
        "words_read": found_words.total(),
    }


def score(expected: dict, store: CacheStore) -> dict[str, dict]:
    """Grade every reader on every document it has fully read."""
    report: dict[str, dict] = {}
    for reader, label in READERS:
        rows, details = {}, []
        for doc_id, doc in expected["documents"].items():
            base_pages, amend_pages = read_pages(store, reader, doc["base"]), read_pages(store, reader, doc_id)
            if base_pages is None or amend_pages is None:
                continue
            base = parse_base_blocks(pages_to_clause_blocks(base_pages), source_file=doc["base"], skip_preamble=True)
            amendment = parse_amendment_blocks(pages_to_clause_blocks(amend_pages), source_file=doc_id)
            got = answers(base, amendment, list(doc["paragraphs"]))
            tally = {"correct": 0, "flagged": 0, "wrong": 0}
            for para, want in doc["paragraphs"].items():
                verdict = grade(want, got[para])
                tally[verdict] += 1
                details.append({"document": doc_id, "paragraph": para, "verdict": verdict, "expected": want, "got": got[para]})
            rows[doc["name"]] = tally | reading_counts(doc["paragraphs"], amend_pages)
        report[label] = {"documents": rows, "details": details}
    return report


def table(report: dict[str, dict]) -> str:
    """Format the results as one short table."""
    lines = [
        "| Pages read by | Paragraphs | Right rule on 1 July 2027 | Check the original | Wrong "
        "| New paragraphs read word for word | Words read correctly |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, data in report.items():
        rows = data["documents"].values()
        if not rows:
            continue
        total = {key: sum(row[key] for row in rows) for key in next(iter(rows))}
        count = total["correct"] + total["flagged"] + total["wrong"]
        lines.append(
            f"| {label} | {count} | {total['correct']} ({100 * total['correct'] / count:.0f}%) "
            f"| {total['flagged']} | {total['wrong']} | {total['word_for_word']} of {total['new_paragraphs']} "
            f"| {100 * total['words_read'] / total['words']:.1f}% |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if args.rebuild:
        EXPECTED.write_text(json.dumps(build_expected(), ensure_ascii=False, indent=1), encoding="utf-8")
    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    if not CACHE.exists():
        raise SystemExit(f"{CACHE} is missing: the page readings have not been recorded yet.")
    report = score(expected, CacheStore.load(CACHE))
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "# Real RBI amendments, read from scanned pages\n\n" + table(report) + f"\n\nSource: {SOURCE}\n"
    OUT.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

"""Score the third test: circulars and questions written for the improved answer step.

The step (`src/inforce/answer/stepped.py`) was written after studying mistakes on the first two
tests, then frozen before Patram saw any of these pages. The questions here were scored once.
It also compares the forms Patram can return a page in, and a page read in two halves.

    python scripts/score_third.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from score_newest import CLOSENESS, READERS, score_reader  # noqa: E402
from score_steps import run as score_steps  # noqa: E402
from score_unseen import patram_answers, table  # noqa: E402

from inforce.eval.runner import load_corpus_and_questions  # noqa: E402
from inforce.readers.cached import CacheStore  # noqa: E402

CORPUS = ROOT / "third_corpus"
CACHE = ROOT / "cache" / "third_cache.json"
FIRST = (ROOT / "synth_corpus", ROOT / "cache" / "recorded_cache.json")
OUT = ROOT / "results" / "third"
FORMATS = (
    ("patram_markdown", "Markdown, whole page"),
    ("patram_markdown_crops", "Markdown, page cut in two halves"),
    ("patram_html", "HTML, whole page"),
    ("patram_json", "JSON, whole page"),
)
FILTERS = (("Plain search", False), ("In-force filter (ours)", True))


def format_table(rows: dict[str, dict]) -> str:
    """One row per form, answered by the same rules so that only the reading differs."""
    lines = ["| Patram returns the page as | Correct (95% range) | Outdated | Right page cited |", "|---|---|---|---|"]
    for name, row in rows.items():
        low, high = row["correct_range"]
        lines.append(f"| {name} | {row['correct_pct']}% ({low} to {high}) | {row['outdated_pct']}% | {row['right_page_pct']}% |")
    return "\n".join(lines)


def small_steps(reader: str) -> dict[str, dict]:
    """Score Patram's saved small-step answers over one reader's pages."""
    return {name: score_steps(CORPUS, CACHE, use_filter, reader=reader) for name, use_filter in FILTERS}


def main() -> None:
    corpus, questions = load_corpus_and_questions(CORPUS)
    store = CacheStore.load(CACHE)
    readers = {label: score_reader(corpus, CORPUS, questions, store, reader) for reader, label in READERS if reader in store.records}
    readers["Patram 1.5, Patram writes in one step"] = patram_answers(corpus, CORPUS, questions, store, "patram_markdown")
    small = small_steps("patram_markdown")
    newest = {f"Newest match, within {round(100 * (1 - c))}% of the best score": score_steps(CORPUS, CACHE, True, closeness=c) for c in CLOSENESS}
    readers["Patram 1.5, Patram writes in small steps"] = {"Plain search": small["Plain search"], **newest, FILTERS[1][0]: small[FILTERS[1][0]]}
    if "tesseract" in store.records:
        readers["Tesseract, Patram writes in small steps"] = small_steps("tesseract")
    formats = {
        label: score_reader(corpus, CORPUS, questions, store, reader)["In-force filter (ours)"]
        for reader, label in FORMATS
        if len(store.records.get(reader, {})) == len(corpus["pages"])
    }
    first = score_steps(*FIRST, True)
    OUT.with_suffix(".json").write_text(json.dumps({"readers": readers, "formats": formats, "first_test_small_steps": first}, indent=1), encoding="utf-8")
    text = (
        f"# Third test: {len(questions)} new questions, {corpus['meta']['num_circulars']} new circulars\n\n{table(readers)}\n\n"
        f"## Which form should Patram return?\n\n{format_table(formats)}\n\n"
        f"The same small steps on the first test, which they were written after: {first['correct_pct']}% correct, "
        f"{first['outdated_pct']}% outdated.\n"
    )
    OUT.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

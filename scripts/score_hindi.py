"""Score Hindi and Hinglish versions of the 120 test questions.

The questions were written separately from the word list in src/inforce/hindi.py.
They are AI-written and not checked by a professional translator. The word list was
finished before this set was scored.
Each one is turned into an English search question, then answered by the same
in-force search over Patram's saved readings as the English test.

    python scripts/score_hindi.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inforce.eval.runner import load_corpus_and_questions, run_single_config  # noqa: E402
from inforce.hindi import to_english_query  # noqa: E402
from inforce.readers.cached import CacheStore  # noqa: E402

QUESTIONS = ROOT / "synth_corpus" / "hindi_questions.json"
CACHE = ROOT / "cache" / "recorded_cache.json"
OUT = ROOT / "results" / "hindi"


def score() -> dict[str, dict]:
    """Run in-force search on the English, Hindi and Hinglish questions."""
    corpus_dir = ROOT / "synth_corpus"
    corpus, questions = load_corpus_and_questions(corpus_dir)
    items = {row["id"]: row for row in json.loads(QUESTIONS.read_text(encoding="utf-8"))}
    missing = [q.question_id for q in questions if q.question_id not in items]
    if missing:
        raise SystemExit(f"No Hindi version for {len(missing)} questions, for example {missing[:3]}")
    store = CacheStore.load(CACHE)

    def asked(text_of) -> list:
        return [replace(q, question=text_of(q)) for q in questions]

    sets = {
        "Original wording": questions,
        "Hindi": asked(lambda q: to_english_query(items[q.question_id]["hindi"])[0]),
        "Hinglish": asked(lambda q: to_english_query(items[q.question_id]["hinglish"])[0]),
        "Hindi, word list off": asked(lambda q: items[q.question_id]["hindi"]),
        "Hinglish, word list off": asked(lambda q: items[q.question_id]["hinglish"]),
    }
    report = {}
    for label, asked_questions in sets.items():
        row, _, _ = run_single_config(corpus, corpus_dir, asked_questions, store, "patram_markdown", "page", True,
                                       translate_hindi="off" not in label)
        report[label] = {"questions": len(asked_questions), **{
            key: row.to_dict()[key] for key in ("answer_acc", "stale_rate", "citation_acc")
        }}
    return report


def table(report: dict[str, dict]) -> str:
    """Format the results as one short table."""
    lines = ["| Questions asked in | Questions | Correct | Outdated | Right page cited |", "|---|---|---|---|---|"]
    for label, row in report.items():
        cells = " | ".join(f"{100 * row[k]['rate']:.1f}%" for k in ("answer_acc", "stale_rate", "citation_acc"))
        lines.append(f"| {label} | {row['questions']} | {cells} |")
    return "\n".join(lines)


def main() -> None:
    if not QUESTIONS.is_file():
        raise SystemExit(f"{QUESTIONS} is missing.")
    report = score()
    OUT.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    text = "# Hindi and Hinglish questions, in-force search on Patram's readings\n\n" + table(report) + "\n"
    OUT.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

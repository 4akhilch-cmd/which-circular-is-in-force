"""Score the second test: new circulars and questions, written after the code was frozen.

Both tests run the same code with the same settings. The questions here were scored once.

    python scripts/score_unseen.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from score_newest import READERS, score_reader  # noqa: E402

from inforce.answer.base import extract_as_of_date  # noqa: E402
from inforce.answer.patram import CachedPatramAnswerer  # noqa: E402
from inforce.eval.metrics import compute_eval_row, is_answer_correct  # noqa: E402
from inforce.eval.runner import _read_pages_from_cache, load_corpus_and_questions, run_single_config  # noqa: E402
from inforce.readers.cached import CachedReader, CacheStore  # noqa: E402

CORPUS = ROOT / "unseen_corpus"
CACHE = ROOT / "cache" / "unseen_cache.json"
OUT = ROOT / "results" / "unseen"


def patram_answers(corpus: dict, corpus_dir: Path, questions: list, store: CacheStore, reader: str) -> dict[str, dict]:
    """Score the answers Patram itself wrote from the top page, with and without the filter."""
    _, by_circular, _ = _read_pages_from_cache(corpus, corpus_dir, CachedReader(store, reader_name=reader))
    rows = {}
    for name, use_filter in (("Plain search", False), ("In-force filter (ours)", True)):
        tag = f"{reader}|page|{'on' if use_filter else 'off'}"
        if sum(key.startswith(tag) for key in store.answers.get("patram_vlm", {})) < len(questions):
            continue
        _, records, chain = run_single_config(corpus, corpus_dir, questions, store, reader, "page", use_filter)
        answerer = CachedPatramAnswerer(store, config_tag=tag)
        written = [
            (q, hits, answerer.answer(q.question, hits, chain, as_of=extract_as_of_date(q.question), pages_by_circular=by_circular))
            for q, hits, _ in records
        ]
        row = compute_eval_row(reader=reader, chunker="page", status_filter=use_filter, top_k=5, records=written)
        rows[name] = {
            "correct_pct": round(100 * row.answer_acc.rate, 1),
            "correct_range": [round(100 * row.answer_acc.ci_low, 1), round(100 * row.answer_acc.ci_high, 1)],
            "outdated_pct": round(100 * row.stale_rate.rate, 1),
            "outdated_range": [round(100 * row.stale_rate.ci_low, 1), round(100 * row.stale_rate.ci_high, 1)],
            "right_page_pct": round(100 * row.citation_acc.rate, 1),
            "by_type": {
                kind: [sum(is_answer_correct(q, a) for q, _, a in written if q.qtype == kind), sum(q.qtype == kind for q in questions)]
                for kind in dict.fromkeys(q.qtype for q in questions)
            },
        }
    return rows


def table(report: dict[str, dict]) -> str:
    """Format every setup as one row."""
    lines = ["| Pages read by | Search | Correct (95% range) | Outdated | Right page cited |", "|---|---|---|---|---|"]
    for reader, rows in report.items():
        for name, row in rows.items():
            low, high = row["correct_range"]
            lines.append(f"| {reader} | {name} | {row['correct_pct']}% ({low} to {high}) | {row['outdated_pct']}% | {row['right_page_pct']}% |")
    return "\n".join(lines)


def main() -> None:
    corpus, questions = load_corpus_and_questions(CORPUS)
    store = CacheStore.load(CACHE)
    report = {label: score_reader(corpus, CORPUS, questions, store, reader) for reader, label in READERS}
    for reader, label in READERS:
        if written := patram_answers(corpus, CORPUS, questions, store, reader):
            report[f"{label}, Patram writes the answer"] = written
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    text = f"# Second test: {len(questions)} unseen questions, {corpus['meta']['num_circulars']} new circulars\n\n{table(report)}\n"
    OUT.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

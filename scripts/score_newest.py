"""Compare the in-force filter with a simpler idea: take the newest matching circular.

"Newest" searches as usual, drops pages dated after the date asked about, keeps the pages whose
search score is close to the best one, and answers from the circular with the latest date.
It never sees which circular replaced which. How close counts as "close" is a setting, so every
setting is reported, including the one that suits this baseline best.

    python scripts/score_newest.py
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path

from inforce.answer.base import extract_as_of_date
from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.eval.metrics import compute_eval_row, is_answer_correct
from inforce.eval.runner import _read_pages_from_cache, load_corpus_and_questions
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain
from inforce.readers.cached import CachedReader, CacheStore
from inforce.retrieve.chunkers import get_chunker
from inforce.retrieve.retriever import CircularRetriever

ROOT = Path(__file__).resolve().parent.parent
READERS = (("patram_markdown", "Patram 1.5"), ("tesseract", "Tesseract"))
CLOSENESS = (0.5, 0.6, 0.7, 0.8, 0.9)
OUT = ROOT / "results" / "newest"


def without_links(chain: SupersessionChain) -> SupersessionChain:
    """Same circulars and dates, but no record of what replaced what."""
    return SupersessionChain(replace(m, links=(), unresolved_refs=()) for m in chain.circulars.values())


def newest_hits(hits: list, chain: SupersessionChain, closeness: float) -> list:
    """Order close matches from newest to oldest circular."""
    if not hits:
        return hits
    close = [h for h in hits if h.score >= closeness * hits[0].score]
    return sorted(close, key=lambda h: (chain.circulars[h.chunk.circular_no].issue_date or date.min, h.score), reverse=True)


def score_reader(corpus: dict, corpus_dir: Path, questions: list, store: CacheStore, reader: str) -> dict:
    chain, by_circular, pages = _read_pages_from_cache(corpus, corpus_dir, CachedReader(store, reader_name=reader))
    dated = without_links(chain)
    chunks = get_chunker("page").chunk(pages)
    answerer = ExtractiveBaselineAnswerer()

    def run(search_chain: SupersessionChain, closeness: float | None, use_filter: bool) -> dict:
        retriever = CircularRetriever(chunks=chunks, chain=search_chain)
        records = []
        for q in questions:
            as_of = extract_as_of_date(q.question)
            asked = to_english_query(q.question)[0]
            hits = retriever.search(asked, top_k=5 if closeness is None else len(chunks), as_of=as_of, filter_superseded=use_filter)
            if closeness is not None:
                hits = newest_hits(hits, search_chain, closeness)
            result = answerer.answer(asked, hits, search_chain, as_of=as_of, pages_by_circular=by_circular)
            records.append((q, hits, result))
        row = compute_eval_row(reader=reader, chunker="page", status_filter=use_filter, top_k=5, records=records)
        by_type: dict[str, list[int]] = {}
        for q, _, result in records:
            tally = by_type.setdefault(q.qtype, [0, 0])
            tally[0] += is_answer_correct(q, result)
            tally[1] += 1
        return {
            "correct_pct": round(100 * row.answer_acc.rate, 1),
            "outdated_pct": round(100 * row.stale_rate.rate, 1),
            "correct_range": [round(100 * row.answer_acc.ci_low, 1), round(100 * row.answer_acc.ci_high, 1)],
            "outdated_range": [round(100 * row.stale_rate.ci_low, 1), round(100 * row.stale_rate.ci_high, 1)],
            "right_page_pct": round(100 * row.citation_acc.rate, 1),
            "by_type": by_type,
        }

    return {
        "Plain search": run(chain, None, False),
        **{f"Newest match, within {round(100 * (1 - c))}% of the best score": run(dated, c, True) for c in CLOSENESS},
        "In-force filter (ours)": run(chain, None, True),
    }


def main() -> None:
    corpus_dir = ROOT / "synth_corpus"
    corpus, questions = load_corpus_and_questions(corpus_dir)
    store = CacheStore.load(ROOT / "cache" / "recorded_cache.json")
    report = {label: score_reader(corpus, corpus_dir, questions, store, reader) for reader, label in READERS}
    OUT.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = ["# Does linking replacements beat taking the newest match?", "",
             "| Pages read by | Search | Correct | Outdated |", "|---|---|---|---|"]
    for label, rows in report.items():
        lines += [f"| {label} | {name} | {r['correct_pct']}% | {r['outdated_pct']}% |" for name, r in rows.items()]
    text = "\n".join(lines) + "\n"
    OUT.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

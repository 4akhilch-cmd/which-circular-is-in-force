"""Score Patram answering one page and one simple question at a time (`SteppedPatramAnswerer`).

Replays the recorded replies on an ordinary computer. `run` also records them when given a model.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from score_newest import newest_hits, without_links  # noqa: E402

from inforce.answer.base import extract_as_of_date  # noqa: E402
from inforce.answer.stepped import SteppedPatramAnswerer, record_steps, replay_steps  # noqa: E402
from inforce.eval.metrics import compute_eval_row, is_answer_correct  # noqa: E402
from inforce.eval.runner import _read_pages_from_cache, load_corpus_and_questions, run_single_config  # noqa: E402
from inforce.hindi import to_english_query  # noqa: E402
from inforce.readers.cached import CachedReader, CacheStore  # noqa: E402
from inforce.retrieve.chunkers import get_chunker  # noqa: E402
from inforce.retrieve.retriever import CircularRetriever  # noqa: E402


def newest_found(questions: list, pages: list, chain, closeness: float) -> list:
    """Search by "take the newest matching circular", which never sees what replaced what."""
    chunks = get_chunker("page").chunk(pages)
    retriever = CircularRetriever(chunks=chunks, chain=chain)
    found = []
    for question in questions:
        asked, as_of = to_english_query(question.question)[0], extract_as_of_date(question.question)
        hits = retriever.search(asked, top_k=len(chunks), as_of=as_of, filter_superseded=True)
        found.append((question, newest_hits(hits, chain, closeness), None))
    return found


def run(corpus_dir: Path, cache: Path, use_filter: bool, reader: str = "patram_markdown", model=None, verbose: bool = False,
        closeness: float | None = None, keep: list | None = None) -> dict:
    """Answer every question and return the scores.

    `closeness` switches to the newest-match search. `keep` collects each question with its answer.
    """
    corpus, questions = load_corpus_and_questions(corpus_dir)
    store = CacheStore.load(cache)
    dated, by_circular, pages = _read_pages_from_cache(corpus, corpus_dir, CachedReader(store, reader_name=reader))
    if closeness is None:
        _, found, chain = run_single_config(corpus, corpus_dir, questions, store, reader, "page", use_filter)
    else:
        chain = without_links(dated)
        found = newest_found(questions, pages, chain, closeness)
    answerer = SteppedPatramAnswerer(record_steps(store, model) if model else replay_steps(store))
    written = []
    for number, (question, hits, _) in enumerate(found, start=1):
        answer = answerer.answer(
            question.question, hits, chain, as_of=extract_as_of_date(question.question), pages_by_circular=by_circular
        )
        written.append((question, hits, answer))
        if model and number % 5 == 0:
            store.save(cache)
        if verbose and not is_answer_correct(question, answer):
            print(question.question_id, question.question[:90], "| GOLD", question.gold_answer, question.gold_replaced_value, question.gold_circular,
                  "| GOT", answer.answer[:120], answer.source_circular, flush=True)
    if model:
        store.save(cache)
    if keep is not None:
        keep += [(question, answer) for question, _, answer in written]
    row = compute_eval_row(reader=reader, chunker="page", status_filter=use_filter, top_k=5, records=written)
    right = Counter(q.qtype for q, _, a in written if is_answer_correct(q, a))
    asked = Counter(q.qtype for q in questions)
    return {
        "correct_pct": round(100 * row.answer_acc.rate, 1),
        "correct_range": [round(100 * row.answer_acc.ci_low, 1), round(100 * row.answer_acc.ci_high, 1)],
        "outdated_pct": round(100 * row.stale_rate.rate, 1),
        "outdated_range": [round(100 * row.stale_rate.ci_low, 1), round(100 * row.stale_rate.ci_high, 1)],
        "right_page_pct": round(100 * row.citation_acc.rate, 1),
        "by_type": {kind: [right[kind], total] for kind, total in asked.items()},
    }

"""Search the saved MMLongBench-Doc readings with every chunker and save which pages were found (no benchmark text).

Needs the full reading cache and the benchmark's own question file, so it runs once; `score_chunking.py` scores the result.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]

from export_benchmark_runs import _load_examples, _select_examples_and_pages  # noqa: E402
from inforce.benchmarks.runner import build_page_inputs_from_cache  # noqa: E402
from inforce.benchmarks.runs import format_page_ref  # noqa: E402
from inforce.links.chain import SupersessionChain  # noqa: E402
from inforce.models import CircularMeta  # noqa: E402
from inforce.readers.cached import CacheStore  # noqa: E402
from inforce.retrieve.chunkers import get_chunker  # noqa: E402
from inforce.retrieve.retriever import CircularRetriever  # noqa: E402

READERS = ("patram_markdown", "tesseract", "docling")
CHUNKERS = ("page", "fixed", "paragraph", "table", "element")
DEPTH = 60
OUT = REPO_ROOT / "cache" / "chunking_runs.json"


def load(cache: Path, data: Path) -> tuple:
    """Load the readings and the benchmark questions chosen for the main run."""
    store = CacheStore.load(cache)
    raw = _load_examples(data, cache)
    examples, pages, _ = _select_examples_and_pages(
        store, raw, cache_path=cache, selection_manifest=None, pages_dir=None, max_pages=None, seed=42, smoke=False
    )
    return store, raw, examples, pages


def search(job: tuple) -> tuple[str, dict]:
    """Run one reader, chunker and scope, and return the pages of the best five pieces, and the best five different pages."""
    cache, data, reader, chunker, scope = job
    store, _, examples, pages = load(cache, data)
    inputs, by_doc, _, _ = build_page_inputs_from_cache(store, reader, pages)
    chain = SupersessionChain([CircularMeta(d, None, d, tuple(p.page_id for p in some)) for d, some in by_doc.items()])
    groups = {None: inputs} if scope == "pooled" else by_doc
    finders = {key: CircularRetriever(get_chunker(chunker).chunk(some), chain, use_dense=False) for key, some in groups.items()}
    ranked = {}
    for ex in examples:
        hits = finders[None if scope == "pooled" else ex.doc_id].search(ex.question, top_k=DEPTH, filter_superseded=False)
        found = [format_page_ref(h.chunk.circular_no, h.chunk.page_num) for h in hits]
        ranked[ex.example_id] = {"pieces": list(dict.fromkeys(found[:5])), "pages": list(dict.fromkeys(found))[:5]}
    print(reader, chunker, scope, flush=True)
    return f"{reader}|{chunker}|{scope}", ranked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    _, raw, examples, _ = load(args.cache, args.data)
    sources = {ex.example_id: list(ex.evidence_sources) for ex in raw}
    questions = {
        ex.example_id: {"doc": ex.doc_id, "pages": [int(p) for p in ex.evidence_pages], "sources": sources[ex.example_id]}
        for ex in examples
        if ex.evidence_pages and not ex.is_unanswerable
    }
    jobs = [(args.cache, args.data, r, c, s) for s in ("pooled", "per_doc") for c in reversed(CHUNKERS) for r in READERS]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = {name: {k: v for k, v in rows.items() if k in questions} for name, rows in pool.map(search, jobs)}
    OUT.write_text(json.dumps({"questions": questions, "runs": runs}, ensure_ascii=False, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()

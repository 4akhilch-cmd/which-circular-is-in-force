"""Have Patram answer the MMLongBench-Doc questions in small steps, from whole pages (needs a GPU).

It uses the readings already saved by `kaggle_mmlongbench.py` and the unchanged answer step from the
third test. Nothing here was tuned on the benchmark. Replies are saved as they arrive.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from export_benchmark_runs import _load_examples, _select_examples_and_pages  # noqa: E402
from kaggle_mmlongbench import download_hf_pdf, list_hf_document_pdfs, render_pdf_pages  # noqa: E402

from inforce.answer.stepped import STEP_STORE, SteppedPatramAnswerer, record_steps  # noqa: E402
from inforce.benchmarks.runner import build_page_inputs_from_cache  # noqa: E402
from inforce.benchmarks.score_phase import _predict_examples  # noqa: E402
from inforce.readers.cached import CacheStore  # noqa: E402

READERS = ("patram_markdown", "tesseract", "docling")


def load(cache: Path, data: Path) -> tuple:
    """Load the saved readings and the questions chosen for the main run."""
    store = CacheStore.load(cache)
    examples, pages, _ = _select_examples_and_pages(
        store, _load_examples(data, cache), cache_path=cache, selection_manifest=None,
        pages_dir=None, max_pages=None, seed=42, smoke=False,
    )
    return store, examples, pages


def with_images(pages: list, work: Path, dataset: str, token: str | None) -> list:
    """Render the page images again, at the size the main run used."""
    available = list_hf_document_pdfs(dataset, token)
    found = {}
    for doc_id in dict.fromkeys(page.doc_id for page in pages):
        pdf = download_hf_pdf(dataset, available[doc_id][0], work / "pdfs", token)
        found.update({page.page_id: page.image_path for page in render_pdf_pages(pdf, work / "pages", doc_id)[0]})
    return [replace(page, image_path=found[page.page_id]) for page in pages]


def record(store: CacheStore, examples: list, pages: list, model, out: Path, readers: tuple[str, ...] = READERS) -> None:
    """Answer every question once per reader, saving Patram's replies after every ten questions."""
    if out.is_file():
        store.answers[STEP_STORE] = json.loads(out.read_text(encoding="utf-8"))
    for reader in readers:
        inputs, by_doc, _, _ = build_page_inputs_from_cache(store, reader, pages)
        answerer, start = SteppedPatramAnswerer(record_steps(store, model)), time.time()
        for first in range(0, len(examples), 10):
            batch = examples[first : first + 10]
            _predict_examples(batch, by_doc, inputs, "page", "per_doc", False, "", None, answerer, 5)
            out.write_text(json.dumps(store.answers[STEP_STORE], ensure_ascii=False), encoding="utf-8")
            print(reader, first + len(batch), round(time.time() - start), flush=True)

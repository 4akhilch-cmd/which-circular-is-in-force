"""The page-splitting comparison: shares are counted per question and match the main benchmark run."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("score_chunking", ROOT / "scripts" / "score_chunking.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_found_counts_only_needed_pages_in_the_first_k() -> None:
    question = {"doc": "a.pdf", "pages": [2, 5]}
    ranked = ["a.pdf#p2", "b.pdf#p5", "a.pdf#p5"]
    found = _load().found
    assert found(ranked, question, 1) == 0.5
    assert found(ranked, question, 2) == 0.5
    assert found(ranked, question, 3) == 1.0
    assert found([], question, 5) == 0.0


@pytest.mark.parametrize("reader", ["patram_markdown", "tesseract", "docling"])
@pytest.mark.parametrize("scope", ["per_doc", "pooled"])
def test_pages_match_the_main_benchmark_run(reader: str, scope: str) -> None:
    runs = json.loads((ROOT / "cache" / "chunking_runs.json").read_text(encoding="utf-8"))["runs"][f"{reader}|element|{scope}"]
    main = json.loads((ROOT / "cache" / "mmlongbench_runs.json").read_text(encoding="utf-8"))["configs"]
    config = next(c for c in main if (c["reader"], c["chunker"], c["scope"], c["answerer"]) == (reader, "element", scope, "extractive_baseline"))
    saved = {row["example_id"]: row["retrieved_page_ids"] for row in config["rows"]}
    assert {qid: row["pieces"] for qid, row in runs.items()} == {qid: saved[qid] for qid in runs}

"""Score the saved MMLongBench-Doc answers again, with page references removed from the answer text.

Our answers end in a reference such as "[report.pdf, p. 6]". Comparing that whole string with the
expected answer marked short, correct answers as wrong. The page is scored on its own (citation), so
this removes it from the answer for every reader alike. Needs the benchmark's own question file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from export_benchmark_runs import _load_examples  # noqa: E402
from inforce.benchmarks.common import strip_page_citations  # noqa: E402
from inforce.benchmarks.metrics import exact_match_score  # noqa: E402
from inforce.benchmarks.mmlongbench import anls_score  # noqa: E402


def rescore(payload: dict, examples: dict) -> None:
    """Replace the answer scores of every saved row."""
    for config in payload["configs"]:
        for row in config["rows"]:
            gold = examples[row["example_id"]]
            text = "not found" if row["abstained"] else strip_page_citations(row["predicted_answer"])
            for key, score in (("anls", anls_score), ("em", exact_match_score)):
                row["scores"][key] = round(float(score(text, gold.answers, is_unanswerable=gold.is_unanswerable)), 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "cache" / "mmlongbench_runs.json")
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.runs.read_text(encoding="utf-8"))
    rescore(payload, {ex.example_id: ex.to_benchmark_example() for ex in _load_examples(args.data, args.runs)})
    args.runs.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

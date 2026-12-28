"""Which way of splitting pages finds the most needed pages? Scores the saved searches in `cache/chunking_runs.json`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from inforce.benchmarks.bootstrap import paired_cluster_bootstrap_ci  # noqa: E402

RUNS = REPO_ROOT / "cache" / "chunking_runs.json"
READERS = {"patram_markdown": "Patram 1.5", "tesseract": "Tesseract", "docling": "Docling"}
CHUNKERS = {
    "page": "Whole page",
    "element": "Tables kept whole, headers repeated",
    "table": "Tables kept whole",
    "paragraph": "Paragraphs",
    "fixed": "Fixed 600 characters",
}
MEASURES = {"top1": ("pages", 1), "top5": ("pages", 5), "pieces5": ("pieces", 5)}
MEASURE_NAMES = {"top1": "first page only", "top5": "first five different pages", "pieces5": "pages covered by the best five pieces"}
SCOPES = {"per_doc": "one document", "pooled": "all 27 documents together"}
SOURCES = {"Pure-text (Plain-text)": "Plain text", "Table": "Tables", "Chart": "Charts", "Figure": "Figures", "Generalized-text (Layout)": "Layout"}


def found(ranked: list[str], question: dict, k: int) -> float:
    """Share of the question's needed pages among the first k pages found."""
    needed = {f"{question['doc']}#p{n}" for n in question["pages"]}
    return len(needed & set(ranked[:k])) / len(needed)


def score(data: dict) -> dict:
    """Average share of needed pages found, for every reader, splitting method and scope, and by type of evidence."""
    questions, runs = data["questions"], data["runs"]
    docs = {qid: q["doc"] for qid, q in questions.items()}
    per = {
        name: {
            measure: {qid: found(rows[qid][field], q, k) for qid, q in questions.items()}
            for measure, (field, k) in MEASURES.items()
        }
        for name, rows in runs.items()
    }

    def mean(name: str, measure: str, ids: list[str]) -> float:
        return round(100 * sum(per[name][measure][i] for i in ids) / len(ids), 1)

    def lead(a: str, b: str, measure: str) -> dict:
        ci = paired_cluster_bootstrap_ci(per[b][measure], per[a][measure], docs, measure, b, a)
        return {"points": round(100 * ci.delta, 1), "range": [round(100 * ci.ci_low, 1), round(100 * ci.ci_high, 1)]}

    by_source = {label: [i for i, q in questions.items() if key in q["sources"]] for key, label in SOURCES.items()}
    return {
        "questions": len(questions),
        "means": {name: {m: mean(name, m, list(questions)) for m in MEASURES} for name in runs},
        "by_source": {
            label: {"questions": len(some), **{f"{r}|{s}": mean(f"{r}|page|{s}", "top5", some) for r in READERS for s in SCOPES}}
            for label, some in by_source.items()
        },
        "leads": {
            f"{scope}|{chunker}|{other}|{m}": lead(f"patram_markdown|{chunker}|{scope}", f"{other}|{chunker}|{scope}", m)
            for scope in SCOPES
            for chunker in CHUNKERS
            for other in ("tesseract", "docling")
            for m in ("top1", "top5")
        },
        "page_vs_other": {
            f"{scope}|{chunker}|{m}": lead(f"patram_markdown|page|{scope}", f"patram_markdown|{chunker}|{scope}", m)
            for scope in SCOPES
            for chunker in CHUNKERS
            for m in ("top5", "pieces5")
            if chunker != "page"
        },
    }


def _range(ci: dict) -> str:
    return f"{ci['points']} ({ci['range'][0]} to {ci['range'][1]})"


def report(res: dict) -> str:
    """The same scores as Markdown tables."""
    lines = [f"# Splitting pages on MMLongBench-Doc ({res['questions']} questions with known pages)", ""]
    lines += ["Each number is the average share of a question's needed pages that was found.", ""]
    for scope, where in SCOPES.items():
        for measure, words in MEASURE_NAMES.items():
            lines += [f"## Searching {where}: {words}", "", "| Pages split by | " + " | ".join(READERS.values()) + " |", "|---|---|---|---|"]
            lines += [f"| {name} | " + " | ".join(f"{res['means'][f'{r}|{c}|{scope}'][measure]}%" for r in READERS) + " |" for c, name in CHUNKERS.items()]
            lines.append("")
    lines += ["## By type of evidence (whole pages, top 5)", "", "| Evidence | Questions | " + " | ".join(f"{name}, {where}" for where in SCOPES.values() for name in READERS.values()) + " |", "|---" * 8 + "|"]
    for label, row in res["by_source"].items():
        lines.append(f"| {label} | {row['questions']} | " + " | ".join(f"{row[f'{r}|{s}']}%" for s in SCOPES for r in READERS) + " |")
    lines += ["", "## Patram's lead in points (95% range, whole documents resampled)", "", "| Search | Split by | Against | Measure | Lead |", "|---|---|---|---|---|"]
    for key, ci in res["leads"].items():
        scope, chunker, other, m = key.split("|")
        lines.append(f"| {SCOPES[scope]} | {CHUNKERS[chunker]} | {READERS[other]} | {MEASURE_NAMES[m]} | {_range(ci)} |")
    lines += ["", "## Whole pages against other splits (Patram)", "", "| Search | Against | Measure | Lead |", "|---|---|---|---|"]
    for key, ci in res["page_vs_other"].items():
        scope, chunker, m = key.split("|")
        lines.append(f"| {SCOPES[scope]} | {CHUNKERS[chunker]} | {MEASURE_NAMES[m]} | {_range(ci)} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    res = score(json.loads(RUNS.read_text(encoding="utf-8")))
    text = report(res)
    (REPO_ROOT / "results" / "chunking.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (REPO_ROOT / "results" / "chunking.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

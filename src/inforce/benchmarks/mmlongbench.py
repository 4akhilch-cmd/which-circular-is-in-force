"""Loader and scorer for MMLongBench-Doc (HF: yubo2333/MMLongBench-Doc).

IMPORTANT LICENCE NOTICE: Do not assume a licence offline. Check the dataset card at
https://huggingface.co/datasets/yubo2333/MMLongBench-Doc before downloading or redistributing.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from inforce.benchmarks.common import (
    BenchmarkExample,
    BenchmarkPage,
    is_abstain_text,
    normalize_text,
    select_stratified_doc_subset,
)
from inforce.eval.metrics import MetricCI
from inforce.links.fuzzy import levenshtein

DATASET_ID = "yubo2333/MMLongBench-Doc"
LICENSE_CHECK_NOTE = (
    "Licence to check (not verified offline): inspect the dataset card at "
    "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc for current terms "
    "and licensing before downloading or redistributing."
)

_PAGE_NUM_SUFFIX_RE = re.compile(r"_p(\d+)$", re.IGNORECASE)
_DIGITS_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class MMLongBenchExample:
    """Single question example from MMLongBench-Doc."""

    example_id: str
    doc_id: str
    question: str
    answers: tuple[str, ...]
    evidence_pages: tuple[int, ...]
    doc_type: str = ""
    answer_format: str = "Str"
    is_unanswerable: bool = False
    evidence_sources: tuple[str, ...] = ()

    def to_benchmark_example(self) -> BenchmarkExample:
        st = self.doc_type or ("unanswerable" if self.is_unanswerable else "default")
        return BenchmarkExample(
            self.example_id, self.doc_id, self.question, self.answers,
            self.evidence_pages, st, self.answer_format, self.is_unanswerable,
        )


@dataclass(frozen=True)
class MMLongBenchPrediction:
    """System output for one MMLongBench-Doc example."""

    example_id: str
    prediction: str
    retrieved_pages: tuple[tuple[str, int], ...] = ()
    is_not_found: bool = False


@dataclass(frozen=True)
class MMLongBenchMetrics:
    """Aggregated MMLongBench-Doc scores."""

    total: int
    answerable_total: int
    unanswerable_total: int
    anls: float
    answerable_anls: float
    evidence_page_recall_at_k: float
    evidence_recall_count: int
    not_found_acc: MetricCI
    top_k: int
    license_note: str = LICENSE_CHECK_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_pages(raw: Any) -> tuple[int, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped == "[]":
            return ()
        try:
            raw = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            raw = [int(x) for x in re.findall(r"\d+", stripped)]
    if isinstance(raw, (list, tuple)):
        return tuple(dict.fromkeys(int(x) for x in raw if str(x).strip().lstrip("-").isdigit()))
    return (int(raw),) if str(raw).strip().lstrip("-").isdigit() else ()


def _parse_answers(raw: Any) -> tuple[tuple[str, ...], bool]:
    if raw is None:
        return ("Not answerable",), True
    items = [str(x).strip() for x in (raw if isinstance(raw, (list, tuple)) else [raw]) if str(x).strip()]
    return (("Not answerable",), True) if (not items or all(is_abstain_text(x) for x in items)) else (tuple(items), False)


def _parse_evidence_sources(raw: Any) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped == "[]":
            return ()
        try:
            parsed = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            parsed = [stripped]
    else:
        parsed = raw
    if isinstance(parsed, (list, tuple)):
        return tuple(dict.fromkeys(str(x).strip() for x in parsed if str(x).strip()))
    val = str(parsed).strip()
    return (val,) if val else ()


def parse_mmlongbench_row(row: Mapping[str, Any], index: int) -> MMLongBenchExample:
    """Convert one raw MMLongBench-Doc record dict into an MMLongBenchExample.

    Handles the real HF `yubo2333/MMLongBench-Doc` parquet schema with STRING columns:
    `doc_id` (PDF file name), `doc_type`, `question`, `answer`, `evidence_pages`
    (e.g. `"[19, 20]"`, 1-based), `evidence_sources` (e.g. `"['Chart']"`),
    and `answer_format` (e.g. `"Str"`; unanswerable rows have `"Not answerable"`).
    """
    if "question" not in row:
        raise ValueError(f"MMLongBench-Doc row {index} missing 'question'. Fields found: {sorted(row.keys())}")
    doc_id = str(row.get("doc_id") or f"doc_{index:04d}").strip()
    ex_id = str(row.get("example_id") or row.get("id") or f"{doc_id}::q{index:04d}")
    answers, is_unans = _parse_answers(row.get("answer"))
    ev_pages = _parse_pages(row.get("evidence_pages"))
    ev_sources = _parse_evidence_sources(row.get("evidence_sources"))
    answer_format = str(row.get("answer_format") or "Str").strip() or "Str"
    is_unans = is_unans or (not ev_pages and is_abstain_text(answers[0]))
    return MMLongBenchExample(
        ex_id,
        doc_id,
        str(row["question"]).strip(),
        answers,
        ev_pages,
        str(row.get("doc_type") or "").strip(),
        answer_format,
        is_unans,
        ev_sources,
    )


def load_mmlongbench_from_json(path: str | Path) -> list[MMLongBenchExample]:
    """Load MMLongBench-Doc examples from a local JSON or JSONL fixture file."""
    raw_text = Path(path).read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if raw_text.startswith("["):
        rows = json.loads(raw_text)
    elif raw_text.startswith("{") and "\n" not in raw_text:
        obj = json.loads(raw_text)
        rows = obj.get("examples", [obj])
    else:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    return [parse_mmlongbench_row(row, idx) for idx, row in enumerate(rows)]


def load_mmlongbench_parquet(parquet_path: str | Path) -> list[MMLongBenchExample]:
    """Load MMLongBench-Doc rows from local parquet file(s) (`data/train-*.parquet`)."""
    target = Path(parquet_path)
    if target.is_dir():
        files = (
            sorted(target.glob("train-*.parquet"))
            or sorted((target / "data").glob("train-*.parquet"))
            or sorted(target.glob("*.parquet"))
            or sorted(target.rglob("*.parquet"))
        )
    else:
        files = [target]
    if not files:
        raise FileNotFoundError(f"No parquet files found at {target}")
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Reading MMLongBench-Doc parquet requires `pyarrow` or `datasets`: pip install -e .[benchmark]"
            ) from exc
        ds = load_dataset("parquet", data_files=[str(f) for f in files], split="train")
        return [parse_mmlongbench_row(dict(r), idx) for idx, r in enumerate(ds)]
    rows: list[dict[str, Any]] = []
    for fp in files:
        rows.extend(pq.read_table(fp).to_pylist())
    return [parse_mmlongbench_row(row, idx) for idx, row in enumerate(rows)]


def load_mmlongbench_from_hf(split: str = "train", dataset_id: str = DATASET_ID) -> list[MMLongBenchExample]:
    """Load MMLongBench-Doc via Hugging Face datasets (only call when download is intended)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Loading from Hugging Face requires `datasets`: pip install -e .[benchmark]") from exc
    return [parse_mmlongbench_row(dict(row), idx) for idx, row in enumerate(load_dataset(dataset_id, split=split))]


def _natural_page_sort_key(path: Path) -> tuple[int, str]:
    m = _PAGE_NUM_SUFFIX_RE.search(path.stem)
    if m:
        return int(m.group(1)), path.name
    nums = _DIGITS_RE.findall(path.stem)
    return (int(nums[-1]) if nums else 0), path.name


def discover_mmlongbench_pages(examples: Sequence[MMLongBenchExample | BenchmarkExample], pages_dir: str | Path) -> list[BenchmarkPage]:
    """Discover rendered page PNGs under `pages_dir` for the referenced documents."""
    root = Path(pages_dir)
    if not root.exists():
        return []
    top_pngs = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    pages: list[BenchmarkPage] = []
    for doc_id in sorted({ex.doc_id for ex in examples}):
        stem = Path(doc_id).stem
        prefix = f"{stem}_p"
        matched = [
            p for p in top_pngs
            if p.stem.startswith(prefix) and p.stem[len(prefix):].isdigit()
        ]
        matched.sort(key=_natural_page_sort_key)
        if matched:
            for idx, img in enumerate(matched, start=1):
                m = _PAGE_NUM_SUFFIX_RE.search(img.stem)
                pnum = int(m.group(1)) if m else idx
                pages.append(BenchmarkPage(doc_id, img.stem, pnum, str(img), stem))
            continue
        sub_dir = root / stem
        if sub_dir.is_dir():
            sub_pngs = sorted(
                (p for p in sub_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
                key=_natural_page_sort_key,
            )
            for idx, img in enumerate(sub_pngs, start=1):
                pages.append(BenchmarkPage(doc_id, f"{stem}_p{idx:02d}", idx, str(img), stem))
    return pages


def match_pdf_by_name(doc_id: str, available_paths: Mapping[str, Any]) -> tuple[str, Any] | None:
    """Locate a document PDF entry by filename without hardcoding subdirectory paths."""
    name = Path(doc_id).name
    candidates = [name] if name.lower().endswith(".pdf") else [f"{name}.pdf", name]
    for cand in candidates:
        if cand in available_paths:
            return cand, available_paths[cand]
    lower_map = {k.lower(): (k, v) for k, v in available_paths.items()}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    stem_lower = Path(name).stem.lower()
    for k, v in available_paths.items():
        if Path(k).stem.lower() == stem_lower:
            return k, v
    return None


def select_document_subset(examples: Sequence[MMLongBenchExample], limit: int | None = None, seed: int = 42) -> list[MMLongBenchExample]:
    """Select a deterministic stratified document-level subset of at most `limit` docs."""
    return select_stratified_doc_subset(examples, limit_docs=limit, seed=seed)


def _example_doc_type(items: Sequence[Any]) -> str:
    labels = [
        str(getattr(x, "doc_type", None) or getattr(x, "stratum", None) or "").strip()
        for x in items
    ]
    labels = [x for x in labels if x]
    return Counter(labels).most_common(1)[0][0] if labels else "Unknown"


def select_stratified_docs_under_page_budget(
    examples: Sequence[MMLongBenchExample | BenchmarkExample],
    page_count_fn: Callable[[str], int | None],
    max_pages: int = 600,
    seed: int = 42,
    size_hint_by_doc: Mapping[str, int] | None = None,
    known_page_counts: Mapping[str, int] | None = None,
    max_docs: int | None = None,
    max_rejects_per_stratum: int = 3,
) -> dict[str, Any]:
    """Select whole documents stratified by `doc_type`, preferring shorter docs under `max_pages`.

    Disclosed bias: ranking candidates by estimated/actual page length selects shorter documents
    than the full MMLongBench-Doc corpus (~47 pages average) to fit a fixed GPU page budget.
    """
    by_doc: dict[str, list[Any]] = defaultdict(list)
    for ex in examples:
        by_doc[ex.doc_id].append(ex)

    rng = random.Random(seed)
    tie_break = {doc_id: rng.random() for doc_id in sorted(by_doc)}
    size_hints = size_hint_by_doc or {}
    known = dict(known_page_counts or {})

    doc_type_map: dict[str, str] = {}
    max_ev_map: dict[str, int] = {}
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(by_doc):
        dt = _example_doc_type(by_doc[doc_id])
        doc_type_map[doc_id] = dt
        max_ev = max((int(p) for ex in by_doc[doc_id] for p in ex.evidence_pages), default=0)
        max_ev_map[doc_id] = max_ev
        by_stratum[dt].append(doc_id)

    def _sort_key(doc_id: str) -> tuple[int, int, int, float]:
        if doc_id in known and known[doc_id] > 0:
            return (0, known[doc_id], int(size_hints.get(doc_id, 0)), tie_break[doc_id])
        ev = max_ev_map[doc_id]
        sz = int(size_hints.get(doc_id, 0))
        if ev > 0:
            return (0, ev, sz, tie_break[doc_id])
        return (1, sz if sz > 0 else 10**9, sz, tie_break[doc_id])

    strata = sorted(by_stratum)
    for st in strata:
        by_stratum[st].sort(key=_sort_key)

    selected_docs: list[dict[str, Any]] = []
    rejected_docs: list[dict[str, Any]] = []
    inspected_counts: dict[str, int] = dict(known)
    reject_streak: dict[str, int] = {st: 0 for st in strata}
    used_pages = 0

    while used_pages < max_pages:
        if max_docs is not None and len(selected_docs) >= max_docs:
            break
        progressed = False
        for st in strata:
            if max_docs is not None and len(selected_docs) >= max_docs:
                break
            if reject_streak[st] >= max_rejects_per_stratum:
                continue
            remaining = max_pages - used_pages
            queue = by_stratum[st]
            while queue:
                cand = queue[0]
                if max_ev_map[cand] > remaining:
                    queue.pop(0)
                    continue
                if cand in inspected_counts and inspected_counts[cand] > remaining:
                    queue.pop(0)
                    continue
                break
            if not queue:
                continue

            doc_id = queue.pop(0)
            progressed = True
            n_pages = inspected_counts.get(doc_id)
            if n_pages is None:
                n_pages = page_count_fn(doc_id)
                if n_pages is not None and n_pages > 0:
                    inspected_counts[doc_id] = int(n_pages)
            if n_pages is None or n_pages <= 0:
                rejected_docs.append({"doc_id": doc_id, "doc_type": st, "reason": "missing_or_unreadable_pdf"})
                continue
            if used_pages + n_pages <= max_pages:
                used_pages += int(n_pages)
                reject_streak[st] = 0
                selected_docs.append({
                    "doc_id": doc_id,
                    "doc_type": st,
                    "pages": int(n_pages),
                    "n_questions": len(by_doc[doc_id]),
                    "max_evidence_page": max_ev_map[doc_id],
                })
            else:
                reject_streak[st] += 1
                rejected_docs.append({
                    "doc_id": doc_id,
                    "doc_type": st,
                    "pages": int(n_pages),
                    "reason": "exceeds_remaining_budget",
                })
        if not progressed:
            break

    selected_ids = [d["doc_id"] for d in selected_docs]
    selected_set = set(selected_ids)
    selected_examples = [ex for ex in examples if ex.doc_id in selected_set]
    doc_type_counts = dict(sorted(Counter(d["doc_type"] for d in selected_docs).items()))
    selection_rule = (
        f"Deterministic fixed-seed (seed={seed}) round-robin stratified selection by doc_type "
        f"under max_pages={max_pages}, preferring shorter documents (ordered within each doc_type "
        f"by exact page count when known, otherwise max(evidence_pages) lower bound, PDF file size, "
        f"and seeded tie-breaker). Disclosed bias: over-represents shorter documents relative to "
        f"the full MMLongBench-Doc corpus (~47 pages/doc average)."
    )
    return {
        "seed": seed,
        "max_pages": max_pages,
        "total_pages": used_pages,
        "num_docs": len(selected_docs),
        "num_examples": len(selected_examples),
        "doc_type_counts": doc_type_counts,
        "selection_rule": selection_rule,
        "selected_doc_ids": selected_ids,
        "selected_docs": selected_docs,
        "rejected_docs": rejected_docs,
        "inspected_page_counts": inspected_counts,
        "selected_examples": selected_examples,
    }


def select_smoke_subset(
    examples: Sequence[MMLongBenchExample | BenchmarkExample],
    page_count_fn: Callable[[str], int | None],
    max_pages: int = 3,
    max_questions: int = 3,
    seed: int = 42,
    size_hint_by_doc: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Select 1 short document, at most `max_pages` pages, and at most `max_questions` questions."""
    by_doc: dict[str, list[Any]] = defaultdict(list)
    for ex in examples:
        by_doc[ex.doc_id].append(ex)

    size_hints = size_hint_by_doc or {}
    rng = random.Random(seed)
    tie_break = {doc_id: rng.random() for doc_id in sorted(by_doc)}

    def _smoke_rank(doc_id: str) -> tuple[int, int, int, int, float]:
        doc_exs = by_doc[doc_id]
        in_window = sum(
            1 for ex in doc_exs
            if (not ex.evidence_pages) or all(1 <= int(p) <= max_pages for p in ex.evidence_pages)
        )
        enough_q = 0 if len(doc_exs) >= max_questions else 1
        enough_window = 0 if in_window >= max_questions else (1 if in_window > 0 else 2)
        max_ev = max((int(p) for ex in doc_exs for p in ex.evidence_pages), default=0)
        sz = int(size_hints.get(doc_id, 0))
        return (enough_q, enough_window, max_ev if max_ev > 0 else 10**6, sz, tie_break[doc_id])

    candidates = sorted(by_doc.keys(), key=_smoke_rank)
    chosen_doc: str | None = None
    chosen_actual_pages = 0
    inspected: dict[str, int] = {}

    for doc_id in candidates:
        n_pages = page_count_fn(doc_id)
        if n_pages is None or n_pages <= 0:
            continue
        inspected[doc_id] = int(n_pages)
        chosen_doc = doc_id
        chosen_actual_pages = int(n_pages)
        break

    if chosen_doc is None:
        raise RuntimeError("Smoke selection could not find any readable document PDF.")

    doc_exs = by_doc[chosen_doc]
    in_window_exs = [
        ex for ex in doc_exs
        if (not ex.evidence_pages) or all(1 <= int(p) <= max_pages for p in ex.evidence_pages)
    ]
    other_exs = [ex for ex in doc_exs if ex not in in_window_exs]
    chosen_examples = (in_window_exs + other_exs)[:max_questions]
    capped_pages = min(chosen_actual_pages, max_pages)
    dt = _example_doc_type(doc_exs)
    selection_rule = (
        f"Smoke test mode (seed={seed}): 1 short document ({chosen_doc}, actual={chosen_actual_pages}p), "
        f"capped to first {capped_pages} page(s) and {len(chosen_examples)} question(s)."
    )
    return {
        "smoke": True,
        "seed": seed,
        "max_pages": max_pages,
        "max_questions": max_questions,
        "total_pages": capped_pages,
        "num_docs": 1,
        "num_examples": len(chosen_examples),
        "doc_type_counts": {dt: 1},
        "selection_rule": selection_rule,
        "selected_doc_ids": [chosen_doc],
        "selected_docs": [{
            "doc_id": chosen_doc,
            "doc_type": dt,
            "pages": capped_pages,
            "actual_pages": chosen_actual_pages,
            "n_questions": len(chosen_examples),
        }],
        "rejected_docs": [],
        "inspected_page_counts": inspected,
        "selected_examples": chosen_examples,
    }


def anls_score(
    prediction: str,
    ground_truths: str | Sequence[str],
    threshold: float = 0.5,
    is_unanswerable: bool = False,
) -> float:
    """Compute Average Normalized Levenshtein Similarity (ANLS) with standard 0.5 cutoff."""
    if is_unanswerable:
        return 1.0 if is_abstain_text(prediction) else 0.0
    if is_abstain_text(prediction):
        return 0.0
    refs = [ground_truths] if isinstance(ground_truths, str) else list(ground_truths)
    pred_norm = normalize_text(prediction)
    best = 0.0
    for ref in refs:
        ref_norm = normalize_text(ref)
        if not ref_norm and not pred_norm:
            return 1.0
        sim = 1.0 - (levenshtein(pred_norm, ref_norm) / max(len(pred_norm), len(ref_norm), 1))
        if sim >= threshold and sim > best:
            best = sim
    return best


def score_mmlongbench(
    examples: Sequence[MMLongBenchExample],
    predictions: Sequence[MMLongBenchPrediction],
    top_k: int = 5,
) -> MMLongBenchMetrics:
    """Score predictions with ANLS, evidence-page recall@k, and not-found accuracy."""
    pred_by_id = {p.example_id: p for p in predictions}
    all_anls: list[float] = []
    ans_anls: list[float] = []
    recalls: list[float] = []
    nf_ok = nf_total = 0

    for ex in examples:
        pred = pred_by_id.get(ex.example_id)
        pred_text = pred.prediction if pred else ""
        abstained = (pred.is_not_found if pred else True) or is_abstain_text(pred_text)
        score = anls_score("not found" if abstained else pred_text, ex.answers, is_unanswerable=ex.is_unanswerable)
        all_anls.append(score)
        if ex.is_unanswerable:
            nf_total += 1
            nf_ok += int(abstained)
        else:
            ans_anls.append(score)
            if ex.evidence_pages:
                hits = pred.retrieved_pages[:top_k] if pred else ()
                hit_pages = {pnum for did, pnum in hits if did == ex.doc_id}
                recalls.append(len(hit_pages & set(ex.evidence_pages)) / len(set(ex.evidence_pages)))

    return MMLongBenchMetrics(
        len(examples), len(ans_anls), nf_total,
        (sum(all_anls) / len(all_anls)) if all_anls else 0.0,
        (sum(ans_anls) / len(ans_anls)) if ans_anls else 0.0,
        (sum(recalls) / len(recalls)) if recalls else 0.0,
        len(recalls), MetricCI.from_counts(nf_ok, nf_total), top_k,
    )


def format_mmlongbench_markdown(metrics: MMLongBenchMetrics) -> str:
    """Format MMLongBench-Doc metrics as a concise Markdown summary table."""
    hdr = "| Examples | ANLS (All) | ANLS (Answerable) | Evidence Page Recall@k | Not-Found Acc (95% CI) |"
    row = (
        f"| {metrics.total} | {metrics.anls * 100:5.1f}% | {metrics.answerable_anls * 100:5.1f}% | "
        f"{metrics.evidence_page_recall_at_k * 100:5.1f}% (n={metrics.evidence_recall_count}, k={metrics.top_k}) | "
        f"{metrics.not_found_acc.fmt()} |"
    )
    return "\n".join([f"> **Dataset licence**: {metrics.license_note}", "", hdr, "| :---: | :---: | :---: | :---: | --- |", row])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Load and inspect MMLongBench-Doc subset.")
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    exs = select_document_subset(load_mmlongbench_from_json(args.fixture), limit=args.limit, seed=args.seed)
    print(f"{LICENSE_CHECK_NOTE}\nSelected {len(exs)} examples across {len({e.doc_id for e in exs})} docs (seed={args.seed}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

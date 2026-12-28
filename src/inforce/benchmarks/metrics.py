"""Public-benchmark metrics: ANLS, EM, Recall@1/3/5, MRR, citation, abstention."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from inforce.benchmarks.bootstrap import (
    PairedBootstrapCI,
    compare_configs_bootstrap,
    paired_bootstrap_ci,
)
from inforce.benchmarks.common import (
    BenchmarkExample,
    BenchmarkPrediction,
    is_abstain_text,
    normalize_text,
    strip_page_citations,
)
from inforce.benchmarks.mmlongbench import anls_score

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _norm_em(text: str) -> str:
    return normalize_text(_PUNCT_RE.sub(" ", text.strip().lower()))


def exact_match_score(
    prediction: str,
    ground_truths: str | Sequence[str],
    is_unanswerable: bool = False,
) -> float:
    """Normalized exact match against any gold answer (or abstention if unanswerable)."""
    if is_unanswerable:
        return 1.0 if is_abstain_text(prediction) else 0.0
    if is_abstain_text(prediction):
        return 0.0
    refs = [ground_truths] if isinstance(ground_truths, str) else list(ground_truths)
    pred_n = _norm_em(prediction)
    return 1.0 if any(_norm_em(ref) == pred_n for ref in refs) else 0.0


def unique_ranked_pages(retrieved_pages: Sequence[tuple[str, int]]) -> list[tuple[str, int]]:
    """Deduplicate retrieved (doc_id, page_num) hits while preserving rank order."""
    seen: set[tuple[str, int]] = set()
    out: list[tuple[str, int]] = []
    for item in retrieved_pages:
        pair = (str(item[0]), int(item[1]))
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def page_recall_at_k(
    doc_id: str,
    evidence_pages: Sequence[int],
    retrieved_pages: Sequence[tuple[str, int]],
    k: int,
) -> float:
    """Fraction of gold evidence pages for `doc_id` found in top-k unique retrieved pages."""
    gold = {(doc_id, int(p)) for p in evidence_pages}
    if not gold:
        return 0.0
    top = set(unique_ranked_pages(retrieved_pages)[:k])
    return len(gold & top) / len(gold)


def reciprocal_rank(
    doc_id: str,
    evidence_pages: Sequence[int],
    retrieved_pages: Sequence[tuple[str, int]],
) -> float:
    """Reciprocal rank of the first retrieved page matching (doc_id, gold_page)."""
    gold = {(doc_id, int(p)) for p in evidence_pages}
    if not gold:
        return 0.0
    for rank, pair in enumerate(unique_ranked_pages(retrieved_pages), start=1):
        if pair in gold:
            return 1.0 / rank
    return 0.0


def citation_correct_score(ex: BenchmarkExample, pred: BenchmarkPrediction | None) -> float:
    """1.0 if primary citation matches a gold (doc_id, page_num), or clean abstention."""
    abstained = (pred is None) or pred.is_not_found or is_abstain_text(pred.prediction)
    if ex.is_unanswerable:
        return 1.0 if (abstained and (pred is None or len(pred.citations) == 0)) else 0.0
    if abstained or pred is None or not pred.citations or not ex.evidence_pages:
        return 0.0
    primary = (str(pred.citations[0][0]), int(pred.citations[0][1]))
    gold = {(ex.doc_id, int(p)) for p in ex.evidence_pages}
    return 1.0 if primary in gold else 0.0


@dataclass(frozen=True)
class PerExampleScores:
    """Per-question benchmark scores used for aggregation and paired bootstrap CIs."""

    example_id: str
    anls: float
    exact_match: float
    recall_at_1: float | None
    recall_at_3: float | None
    recall_at_5: float | None
    mrr: float | None
    citation_correct: float
    is_unanswerable: bool
    abstained: bool


@dataclass(frozen=True)
class AbstentionMetrics:
    """Precision, recall, and F1 for abstention on unanswerable questions."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Aggregated benchmark metrics plus per-example vectors."""

    total: int
    answerable_total: int
    unanswerable_total: int
    anls: float
    exact_match: float
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    citation_correctness: float
    abstention: AbstentionMetrics
    per_example: tuple[PerExampleScores, ...] = ()

    def summary_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("per_example", None)
        return data

    def metric_map(self, metric_name: str) -> dict[str, float]:
        return {
            row.example_id: float(val)
            for row in self.per_example
            if (val := getattr(row, metric_name)) is not None
        }


def _mean(values: Sequence[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def _score_one(ex: BenchmarkExample, pred: BenchmarkPrediction | None) -> PerExampleScores:
    pred_text = strip_page_citations(pred.prediction) if pred else ""
    abstained = (pred is None) or pred.is_not_found or is_abstain_text(pred.prediction)
    effective = "not found" if abstained else pred_text
    anls = anls_score(effective, ex.answers, is_unanswerable=ex.is_unanswerable)
    em = exact_match_score(effective, ex.answers, is_unanswerable=ex.is_unanswerable)
    has_ev = (not ex.is_unanswerable) and bool(ex.evidence_pages)
    hits = pred.retrieved_pages if pred else ()
    return PerExampleScores(
        ex.example_id,
        anls,
        em,
        page_recall_at_k(ex.doc_id, ex.evidence_pages, hits, 1) if has_ev else None,
        page_recall_at_k(ex.doc_id, ex.evidence_pages, hits, 3) if has_ev else None,
        page_recall_at_k(ex.doc_id, ex.evidence_pages, hits, 5) if has_ev else None,
        reciprocal_rank(ex.doc_id, ex.evidence_pages, hits) if has_ev else None,
        citation_correct_score(ex, pred),
        ex.is_unanswerable,
        abstained,
    )


def _compute_abstention(rows: Sequence[PerExampleScores]) -> AbstentionMetrics:
    tp = sum(1 for r in rows if r.is_unanswerable and r.abstained)
    fp = sum(1 for r in rows if (not r.is_unanswerable) and r.abstained)
    fn = sum(1 for r in rows if r.is_unanswerable and (not r.abstained))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return AbstentionMetrics(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)


def score_benchmark(
    examples: Sequence[BenchmarkExample],
    predictions: Sequence[BenchmarkPrediction],
) -> BenchmarkMetrics:
    """Compute all Track-2 benchmark metrics over aligned examples and predictions."""
    pred_by_id = {p.example_id: p for p in predictions}
    rows = tuple(_score_one(ex, pred_by_id.get(ex.example_id)) for ex in examples)
    r1 = [r.recall_at_1 for r in rows if r.recall_at_1 is not None]
    r3 = [r.recall_at_3 for r in rows if r.recall_at_3 is not None]
    r5 = [r.recall_at_5 for r in rows if r.recall_at_5 is not None]
    mrrs = [r.mrr for r in rows if r.mrr is not None]
    unans = sum(1 for r in rows if r.is_unanswerable)
    return BenchmarkMetrics(
        len(rows),
        len(rows) - unans,
        unans,
        _mean([r.anls for r in rows]),
        _mean([r.exact_match for r in rows]),
        _mean(r1),
        _mean(r3),
        _mean(r5),
        _mean(mrrs),
        _mean([r.citation_correct for r in rows]),
        _compute_abstention(rows),
        rows,
    )


__all__ = [
    "AbstentionMetrics",
    "BenchmarkMetrics",
    "PairedBootstrapCI",
    "PerExampleScores",
    "citation_correct_score",
    "compare_configs_bootstrap",
    "exact_match_score",
    "page_recall_at_k",
    "paired_bootstrap_ci",
    "reciprocal_rank",
    "score_benchmark",
    "unique_ranked_pages",
]

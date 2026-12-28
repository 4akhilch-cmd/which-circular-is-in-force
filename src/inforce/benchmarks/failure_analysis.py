"""Stage-level failure analysis (read, retrieve, answer) for benchmark questions."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from inforce.benchmarks.common import (
    BenchmarkExample,
    BenchmarkPrediction,
    is_abstain_text,
    normalize_text,
)
from inforce.benchmarks.metrics import exact_match_score, unique_ranked_pages
from inforce.benchmarks.mmlongbench import anls_score

_STRIP_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _compact_norm(text: str) -> str:
    return normalize_text(_STRIP_RE.sub(" ", text.replace(",", "")))


def answer_present_in_text(answers: Sequence[str], page_text: str) -> bool:
    """Return True if any gold answer appears in the reader's extracted page text."""
    if not page_text or not page_text.strip():
        return False
    norm_page = _compact_norm(page_text)
    page_tokens = set(norm_page.split())
    for ans in answers:
        norm_ans = _compact_norm(ans)
        if not norm_ans:
            continue
        if norm_ans in norm_page:
            return True
        ans_tokens = [t for t in norm_ans.split() if len(t) > 1]
        if ans_tokens and (sum(1 for t in ans_tokens if t in page_tokens) / len(ans_tokens)) >= 0.8:
            return True
    return False


def _gold_rank(
    doc_id: str,
    evidence_pages: Sequence[int],
    retrieved_pages: Sequence[tuple[str, int]],
) -> int | None:
    gold = {(doc_id, int(p)) for p in evidence_pages}
    for rank, pair in enumerate(unique_ranked_pages(retrieved_pages), start=1):
        if pair in gold:
            return rank
    return None


@dataclass(frozen=True)
class QuestionFailure:
    """Per-question stage attribution record."""

    example_id: str
    doc_id: str
    stage: str  # "ok", "read", "retrieve", "answer"
    reason: str
    anls: float
    exact_match: float
    gold_in_read: bool | None
    gold_rank: int | None
    prediction: str
    gold_answers: tuple[str, ...]


@dataclass(frozen=True)
class FailureReport:
    """Aggregated stage-level failure report for one benchmark configuration."""

    config_name: str
    total: int
    stage_counts: dict[str, int]
    items: tuple[QuestionFailure, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "total": self.total,
            "stage_counts": dict(self.stage_counts),
            "items": [asdict(item) for item in self.items],
        }


def _determine_stage(
    ex: BenchmarkExample,
    anls: float,
    em: float,
    abstained: bool,
    combined_gold: str,
    in_read: bool | None,
    rank: int | None,
    top_k: int,
) -> tuple[str, str]:
    if anls >= 0.5 or em == 1.0:
        return "ok", "correct"
    if ex.is_unanswerable:
        return "answer", "failed_to_abstain_on_unanswerable"
    if ex.evidence_pages and not combined_gold:
        return "read", "gold_page_missing_or_empty"
    if ex.evidence_pages and in_read is False:
        return "read", "gold_answer_missing_from_read_text"
    if ex.evidence_pages and (rank is None or rank > top_k):
        return "retrieve", f"gold_page_not_in_top_{top_k}"
    if abstained:
        return "answer", "false_abstention_with_gold_page"
    return "answer", "wrong_answer_with_gold_page"


def _classify_question(
    ex: BenchmarkExample,
    pred: BenchmarkPrediction | None,
    page_texts: Mapping[tuple[str, int], str],
    top_k: int,
) -> QuestionFailure:
    pred_text = pred.prediction if pred else ""
    abstained = (pred is None) or pred.is_not_found or is_abstain_text(pred_text)
    eff_pred = "not found" if abstained else pred_text
    anls = anls_score(eff_pred, ex.answers, is_unanswerable=ex.is_unanswerable)
    em = exact_match_score(eff_pred, ex.answers, is_unanswerable=ex.is_unanswerable)
    rank = _gold_rank(ex.doc_id, ex.evidence_pages, pred.retrieved_pages if pred else ()) if ex.evidence_pages else None
    combined_gold = "\n".join(page_texts.get((ex.doc_id, int(p)), "") for p in ex.evidence_pages).strip()
    in_read = answer_present_in_text(ex.answers, combined_gold) if (not ex.is_unanswerable and ex.evidence_pages) else None
    stage, reason = _determine_stage(ex, anls, em, abstained, combined_gold, in_read, rank, top_k)
    return QuestionFailure(ex.example_id, ex.doc_id, stage, reason, anls, em, in_read, rank, eff_pred, ex.answers)


def analyze_failures(
    config_name: str,
    examples: Sequence[BenchmarkExample],
    predictions: Sequence[BenchmarkPrediction],
    page_texts_by_doc_page: Mapping[tuple[str, int], str],
    top_k: int = 5,
) -> FailureReport:
    """Attribute each benchmark question to ok / read / retrieve / answer."""
    pred_by_id = {p.example_id: p for p in predictions}
    items = tuple(
        _classify_question(ex, pred_by_id.get(ex.example_id), page_texts_by_doc_page, top_k)
        for ex in examples
    )
    counts = Counter(item.stage for item in items)
    stage_counts = {stage: counts.get(stage, 0) for stage in ("ok", "read", "retrieve", "answer")}
    return FailureReport(
        config_name=config_name,
        total=len(items),
        stage_counts=stage_counts,
        items=items,
    )


def format_failure_report_markdown(report: FailureReport, max_rows: int = 50) -> str:
    """Format the per-question stage failure analysis as Markdown."""
    c = report.stage_counts
    lines = [
        f"## Failure Analysis: `{report.config_name}`",
        "",
        f"Total: **{report.total}** | OK: **{c['ok']}** | Read failures: **{c['read']}** | "
        f"Retrieve failures: **{c['retrieve']}** | Answer failures: **{c['answer']}**",
        "",
        "| Example ID | Doc ID | Stage | Reason | Gold in Read | Gold Rank | Prediction | Gold |",
        "| --- | --- | :---: | --- | :---: | :---: | --- | --- |",
    ]
    failed = [item for item in report.items if item.stage != "ok"]
    shown = failed[:max_rows] if failed else list(report.items[:max_rows])
    for item in shown:
        gold_str = " / ".join(item.gold_answers)[:50].replace("|", "/")
        pred_str = item.prediction[:50].replace("|", "/")
        rank_str = str(item.gold_rank) if item.gold_rank is not None else "-"
        read_str = "-" if item.gold_in_read is None else ("yes" if item.gold_in_read else "no")
        lines.append(
            f"| {item.example_id} | {item.doc_id} | `{item.stage}` | {item.reason} | "
            f"{read_str} | {rank_str} | {pred_str} | {gold_str} |"
        )
    return "\n".join(lines)

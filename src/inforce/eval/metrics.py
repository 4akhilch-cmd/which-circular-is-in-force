"""Evaluation metrics and 95% Wilson score confidence intervals."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any

from inforce.models import AnswerResult, Question, RetrievalHit
from inforce.quality import UNREADABLE_ANSWER

_WS_RE = re.compile(r"\s+")


def normalize_value(text: str) -> str:
    """Normalize a regulatory value for fair exact/substring comparison."""
    cleaned = text.strip().lower()
    cleaned = cleaned.replace(",", "")
    cleaned = _WS_RE.sub(" ", cleaned)
    return cleaned


def wilson_ci(successes: int, total: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Return (rate, low_95, high_95) using the Wilson score interval."""
    if total <= 0:
        return (0.0, 0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (p, max(0.0, center - margin), min(1.0, center + margin))


def format_ci(rate: float, low: float, high: float) -> str:
    """Format a proportion and its 95% CI as '85.0% [77.5, 90.3]'."""
    return f"{rate * 100:5.1f}% [{low * 100:4.1f}, {high * 100:4.1f}]"


def is_sent_to_review(result: AnswerResult) -> bool:
    """Return True if the page quality gate routed this answer to human review."""
    return result.is_unreadable or normalize_value(result.answer) == normalize_value(UNREADABLE_ANSWER)


def is_answer_correct(question: Question, result: AnswerResult) -> bool:
    """Check whether the predicted AnswerResult matches the gold answer."""
    if is_sent_to_review(result):
        return False
    if question.qtype == "not_found":
        return result.is_not_found or normalize_value(result.answer) == "not found"
    if result.is_not_found:
        return False

    pred = normalize_value(result.answer)
    gold = normalize_value(question.gold_answer)
    if gold not in pred:
        return False

    if question.qtype == "what_changed" and question.gold_replaced_value:
        gold_old = normalize_value(question.gold_replaced_value)
        pred_old = normalize_value(result.replaced_value or "")
        return (gold_old in pred) or (gold_old in pred_old)
    return True


def is_answered_wrong(question: Question, result: AnswerResult) -> bool:
    """Return True if the system gave a wrong (or falsely abstained) answer without review."""
    return (not is_sent_to_review(result)) and (not is_answer_correct(question, result))


def is_stale_answer(question: Question, result: AnswerResult) -> bool:
    """Return True if an answerable question was answered using a superseded/stale value."""
    if question.qtype == "not_found" or result.is_not_found or is_sent_to_review(result):
        return False
    if is_answer_correct(question, result):
        return False

    pred = normalize_value(result.answer)
    if result.source_status == "superseded":
        return True
    for stale in question.stale_values:
        s_norm = normalize_value(stale)
        if s_norm and s_norm in pred:
            return True
    return False


def is_citation_correct(question: Question, result: AnswerResult) -> bool:
    """Check whether the primary citation matches [gold_circular, gold_page]."""
    if is_sent_to_review(result):
        return False
    if question.qtype == "not_found":
        return result.is_not_found and len(result.citations) == 0
    if not result.citations or question.gold_circular is None:
        return False
    primary = result.citations[0]
    if primary.circular_no != question.gold_circular:
        return False
    if question.gold_page is not None and primary.page_num != question.gold_page:
        return False
    return True


def is_recall_hit(question: Question, hits: list[RetrievalHit]) -> bool:
    """Check whether gold (circular_no, page_num) appears in top-k retrieval hits."""
    if question.gold_circular is None:
        return False
    for hit in hits:
        if hit.chunk.circular_no == question.gold_circular:
            if question.gold_page is None or hit.chunk.page_num == question.gold_page:
                return True
    return False


@dataclass(frozen=True)
class MetricCI:
    """Proportion metric with counts and 95% Wilson CI."""

    successes: int
    total: int
    rate: float
    ci_low: float
    ci_high: float

    @classmethod
    def from_counts(cls, successes: int, total: int) -> "MetricCI":
        rate, low, high = wilson_ci(successes, total)
        return cls(successes=successes, total=total, rate=rate, ci_low=low, ci_high=high)

    def fmt(self) -> str:
        return format_ci(self.rate, self.ci_low, self.ci_high)


@dataclass(frozen=True)
class EvalRow:
    """Aggregated evaluation result for one (reader, chunker, filter, gate) configuration."""

    reader: str
    chunker: str
    status_filter: bool
    top_k: int
    answer_acc: MetricCI
    stale_rate: MetricCI
    citation_acc: MetricCI
    recall_at_k: MetricCI
    not_found_acc: MetricCI
    quality_gate: bool = False
    answered_wrong_rate: MetricCI = MetricCI(0, 0, 0.0, 0.0, 0.0)
    sent_to_review_rate: MetricCI = MetricCI(0, 0, 0.0, 0.0, 0.0)
    patram_answer_acc: MetricCI | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_eval_row(
    reader: str,
    chunker: str,
    status_filter: bool,
    top_k: int,
    records: list[tuple[Question, list[RetrievalHit], AnswerResult]],
    quality_gate: bool = False,
    patram_records: list[tuple[Question, AnswerResult]] | None = None,
) -> EvalRow:
    """Aggregate per-question outcomes into an EvalRow with 95% CIs."""
    ans_ok = 0
    wrong_cnt = 0
    review_cnt = 0
    cit_ok = 0
    stale_cnt = 0
    answerable_total = 0
    recall_ok = 0
    nf_ok = 0
    nf_total = 0

    for q, hits, res in records:
        if is_sent_to_review(res):
            review_cnt += 1
        elif is_answer_correct(q, res):
            ans_ok += 1
        else:
            wrong_cnt += 1

        if is_citation_correct(q, res):
            cit_ok += 1
        if q.qtype == "not_found":
            nf_total += 1
            if is_answer_correct(q, res):
                nf_ok += 1
        else:
            answerable_total += 1
            if is_stale_answer(q, res):
                stale_cnt += 1
            if is_recall_hit(q, hits):
                recall_ok += 1

    patram_acc: MetricCI | None = None
    if patram_records:
        p_ok = sum(1 for q, res in patram_records if is_answer_correct(q, res))
        patram_acc = MetricCI.from_counts(p_ok, len(patram_records))

    total = len(records)
    return EvalRow(
        reader=reader,
        chunker=chunker,
        status_filter=status_filter,
        top_k=top_k,
        answer_acc=MetricCI.from_counts(ans_ok, total),
        stale_rate=MetricCI.from_counts(stale_cnt, answerable_total),
        citation_acc=MetricCI.from_counts(cit_ok, total),
        recall_at_k=MetricCI.from_counts(recall_ok, answerable_total),
        not_found_acc=MetricCI.from_counts(nf_ok, nf_total),
        quality_gate=quality_gate,
        answered_wrong_rate=MetricCI.from_counts(wrong_cnt, total),
        sent_to_review_rate=MetricCI.from_counts(review_cnt, total),
        patram_answer_acc=patram_acc,
    )

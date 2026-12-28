"""Evaluation metrics, confidence intervals, and matrix runner."""

from inforce.eval.metrics import (
    EvalRow,
    MetricCI,
    compute_eval_row,
    format_ci,
    is_answer_correct,
    is_answered_wrong,
    is_citation_correct,
    is_recall_hit,
    is_sent_to_review,
    is_stale_answer,
    normalize_value,
    wilson_ci,
)
from inforce.eval.runner import (
    export_demo_bundle,
    format_markdown_table,
    load_corpus_and_questions,
    run_eval_matrix,
    run_single_config,
)

__all__ = [
    "EvalRow",
    "MetricCI",
    "compute_eval_row",
    "export_demo_bundle",
    "format_ci",
    "format_markdown_table",
    "is_answer_correct",
    "is_answered_wrong",
    "is_citation_correct",
    "is_recall_hit",
    "is_sent_to_review",
    "is_stale_answer",
    "load_corpus_and_questions",
    "normalize_value",
    "run_eval_matrix",
    "run_single_config",
    "wilson_ci",
]

"""Markdown formatting for benchmark evaluation tables, CIs, Hindi gap, and failures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from inforce.benchmarks.failure_analysis import FailureReport, format_failure_report_markdown


def _fmt_pct(val: float) -> str:
    return f"{val * 100:5.1f}%"


def _format_config_table(configs: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = [
        "| Reader | Chunker | Scope | Retrieval | Status | ANLS | EM | R@1 | R@3 | R@5 | MRR | Cit | Abst P/R |",
        "| --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in configs:
        if cfg["status"] != "ok":
            reason = str(cfg.get("reason", "not run"))[:45].replace("|", "/")
            lines.append(
                f"| `{cfg['reader']}` | `{cfg['chunker']}` | `{cfg['scope']}` | `{cfg['retrieval']}` | "
                f"*not run* ({reason}) | - | - | - | - | - | - | - | - |"
            )
            continue
        m = cfg["metrics"]
        ab = m["abstention"]
        ab_str = f"{_fmt_pct(ab['precision'])}/{_fmt_pct(ab['recall'])}" if (ab["tp"] + ab["fp"] + ab["fn"]) > 0 else "n/a"
        lines.append(
            f"| `{cfg['reader']}` | `{cfg['chunker']}` | `{cfg['scope']}` | `{cfg['retrieval']}` | ok | "
            f"{_fmt_pct(m['anls'])} | {_fmt_pct(m['exact_match'])} | {_fmt_pct(m['recall_at_1'])} | "
            f"{_fmt_pct(m['recall_at_3'])} | {_fmt_pct(m['recall_at_5'])} | {_fmt_pct(m['mrr'])} | "
            f"{_fmt_pct(m['citation_correctness'])} | {ab_str} |"
        )
    return lines


def _format_bootstrap_table(comparisons: Sequence[Mapping[str, Any]]) -> list[str]:
    if not comparisons:
        return []
    lines = [
        "",
        "## Paired Bootstrap 95% Confidence Intervals (B - A)",
        "",
        "| Config A | Config B | Metric | Mean A | Mean B | Delta (B-A) | 95% CI | n |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in comparisons:
        lines.append(
            f"| `{c['config_a']}` | `{c['config_b']}` | `{c['metric']}` | {_fmt_pct(c['mean_a'])} | "
            f"{_fmt_pct(c['mean_b'])} | {c['delta'] * 100:+5.1f} pp | "
            f"[{c['ci_low'] * 100:+5.1f}, {c['ci_high'] * 100:+5.1f}] pp | {c['n_pairs']} |"
        )
    return lines


def _format_hindi_section(hindi: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Paired Hindi Question Gap", ""]
    if hindi.get("status") != "ok":
        lines.append(f"*Not run*: {hindi.get('reason', 'not provided')}")
        return lines
    lines.append(f"Config: `{hindi['config_name']}` | Paired examples: **{hindi['n_paired']}**")
    lines.append("")
    lines.append("| Metric | English | Hindi | Gap (Hi - En) | 95% CI |")
    lines.append("| --- | :---: | :---: | :---: | :---: |")
    for row in hindi.get("paired_gap_hi_minus_en", []):
        lines.append(
            f"| `{row['metric']}` | {_fmt_pct(row['mean_a'])} | {_fmt_pct(row['mean_b'])} | "
            f"{row['delta'] * 100:+5.1f} pp | [{row['ci_low'] * 100:+5.1f}, {row['ci_high'] * 100:+5.1f}] pp |"
        )
    return lines


def format_benchmark_markdown(
    payload: Mapping[str, Any],
    failure_report: FailureReport | None = None,
) -> str:
    """Format benchmark JSON payload into a reproducible Markdown results report."""
    lines = [
        f"# Benchmark Results: {payload['benchmark']} ({payload['split']})",
        "",
        f"- **Seed**: `{payload['seed']}` | **Examples**: `{payload['n_examples']}` across `{payload['n_docs']}` documents",
        f"- **Model**: `{payload['model_id']}` (revision: `{payload['model_revision']}`)",
        f"- **Simulated outputs**: `{payload['simulated']}`",
    ]
    if payload.get("license_note"):
        lines.append(f"- **Licence**: {payload['license_note']}")
    runtime = payload.get("runtime") or {}
    if runtime:
        rt_parts = [f"{k}=`{v}`" for k, v in runtime.items() if v is not None]
        if rt_parts:
            lines.append(f"- **Runtime options**: {', '.join(rt_parts)}")
    truncs = payload.get("truncations") or []
    if truncs or runtime:
        lines.append(f"- **Truncated outputs**: `{len(truncs)}`")
    selection = payload.get("selection") or {}
    if selection.get("selection_rule"):
        lines.append(f"- **Selection rule (disclosed bias)**: {selection['selection_rule']}")
    lines.extend(["", "## Configuration Matrix", ""])
    lines.extend(_format_config_table(payload.get("configs", [])))
    lines.extend(_format_bootstrap_table(payload.get("bootstrap_comparisons", [])))
    lines.extend(_format_hindi_section(payload.get("hindi_paired", {})))
    if failure_report is not None:
        lines.extend(["", format_failure_report_markdown(failure_report)])
    return "\n".join(lines) + "\n"

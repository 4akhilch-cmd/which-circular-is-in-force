"""Reproducible CPU scoring and reporting from dataset-free benchmark runs JSON.

Recomputes retrieval (R@1/3/5, MRR), citation correctness, abstention P/R, and
document-clustered paired bootstrap 95% CIs directly from per-question run rows,
while aggregating frozen per-question ANLS and EM scores (since gold answers are
not redistributed).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from inforce.benchmarks.bootstrap import PairedBootstrapCI, paired_cluster_bootstrap_ci
from inforce.benchmarks.common import BenchmarkExample, BenchmarkPrediction
from inforce.benchmarks.metrics import (
    BenchmarkMetrics,
    PerExampleScores,
    _compute_abstention,
    _mean,
    citation_correct_score,
    page_recall_at_k,
    reciprocal_rank,
)

PRIMARY_READER = "patram_markdown"
BASELINE_READERS: tuple[str, ...] = ("tesseract", "docling")
CLUSTER_BOOTSTRAP_METRICS: tuple[str, ...] = ("recall_at_5", "mrr", "citation_correct", "anls")
FORBIDDEN_EXPORT_KEYS: frozenset[str] = frozenset({"text", "question"})

COLUMN_PROVENANCE: dict[str, Any] = {
    "recomputed_from_rows": [
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "mrr",
        "citation_correctness",
        "abstention (precision, recall, f1, tp, fp, fn)",
        "paired_bootstrap_95ci (clustered by document, seed=42)",
    ],
    "aggregated_from_frozen_per_question_scores": [
        "anls",
        "exact_match",
    ],
    "reason": (
        "MMLongBench-Doc states no dataset licence on its Hugging Face card, so page text, "
        "question text, and gold answer text are not redistributed. Per-question ANLS and EM "
        "scores were computed against gold answers during export and frozen in "
        "cache/mmlongbench_runs.json; all retrieval, citation, abstention, and clustered "
        "bootstrap metrics are recomputed directly from the committed per-question rows."
    ),
}


def format_page_ref(doc_id: str, page_num: int) -> str:
    """Encode a (doc_id, page_num) pair as a lossless page reference string."""
    return f"{doc_id}#p{int(page_num)}"


def parse_page_ref(page_ref: str) -> tuple[str, int]:
    """Decode a page reference string created by `format_page_ref`."""
    if "#p" not in page_ref:
        raise ValueError(f"Invalid page reference '{page_ref}': expected '<doc_id>#p<page_num>'.")
    doc_id, pnum_str = page_ref.rsplit("#p", 1)
    return doc_id, int(pnum_str)


def find_forbidden_keys(obj: Any, forbidden: frozenset[str] = FORBIDDEN_EXPORT_KEYS, prefix: str = "") -> list[str]:
    """Recursively locate any forbidden dictionary keys in a JSON-compatible structure."""
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in forbidden:
                hits.append(path)
            hits.extend(find_forbidden_keys(v, forbidden=forbidden, prefix=path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_keys(item, forbidden=forbidden, prefix=f"{prefix}[{idx}]"))
    return hits


def _recompute_config_metrics(rows: Sequence[Mapping[str, Any]]) -> tuple[BenchmarkMetrics, dict[str, str]]:
    """Recompute BenchmarkMetrics from exported per-question rows using existing metrics helpers."""
    per_ex: list[PerExampleScores] = []
    doc_by_example: dict[str, str] = {}
    for row in rows:
        ex_id = str(row["example_id"])
        doc_id = str(row["doc_id"])
        doc_by_example[ex_id] = doc_id

        answerable = bool(row["answerable"])
        is_unanswerable = not answerable
        abstained = bool(row["abstained"])
        gold_pages = tuple(int(p) for p in row.get("gold_evidence_pages", ()))
        retrieved = tuple(parse_page_ref(str(ref)) for ref in row.get("retrieved_page_ids", ()))
        cited_raw = row.get("cited_page_id")
        citations = (parse_page_ref(str(cited_raw)),) if cited_raw else ()

        ex_stub = BenchmarkExample(
            example_id=ex_id,
            doc_id=doc_id,
            question="",
            answers=(),
            evidence_pages=gold_pages,
            is_unanswerable=is_unanswerable,
        )
        pred_stub = BenchmarkPrediction(
            example_id=ex_id,
            prediction=str(row.get("predicted_answer", "")),
            retrieved_pages=retrieved,
            citations=citations,
            is_not_found=abstained,
        )

        has_ev = answerable and bool(gold_pages)
        r1 = page_recall_at_k(doc_id, gold_pages, retrieved, 1) if has_ev else None
        r3 = page_recall_at_k(doc_id, gold_pages, retrieved, 3) if has_ev else None
        r5 = page_recall_at_k(doc_id, gold_pages, retrieved, 5) if has_ev else None
        mrr = reciprocal_rank(doc_id, gold_pages, retrieved) if has_ev else None
        cit_score = citation_correct_score(ex_stub, pred_stub)

        frozen = row.get("scores", {})
        anls = float(frozen["anls"])
        em = float(frozen["em"])

        per_ex.append(
            PerExampleScores(
                example_id=ex_id,
                anls=anls,
                exact_match=em,
                recall_at_1=r1,
                recall_at_3=r3,
                recall_at_5=r5,
                mrr=mrr,
                citation_correct=cit_score,
                is_unanswerable=is_unanswerable,
                abstained=abstained,
            )
        )

    r1_vals = [r.recall_at_1 for r in per_ex if r.recall_at_1 is not None]
    r3_vals = [r.recall_at_3 for r in per_ex if r.recall_at_3 is not None]
    r5_vals = [r.recall_at_5 for r in per_ex if r.recall_at_5 is not None]
    mrr_vals = [r.mrr for r in per_ex if r.mrr is not None]
    unans = sum(1 for r in per_ex if r.is_unanswerable)

    metrics = BenchmarkMetrics(
        total=len(per_ex),
        answerable_total=len(per_ex) - unans,
        unanswerable_total=unans,
        anls=_mean([r.anls for r in per_ex]),
        exact_match=_mean([r.exact_match for r in per_ex]),
        recall_at_1=_mean(r1_vals),
        recall_at_3=_mean(r3_vals),
        recall_at_5=_mean(r5_vals),
        mrr=_mean(mrr_vals),
        citation_correctness=_mean([r.citation_correct for r in per_ex]),
        abstention=_compute_abstention(per_ex),
        per_example=tuple(per_ex),
    )
    return metrics, doc_by_example


def _build_clustered_comparisons(
    completed: Sequence[dict[str, Any]],
    *,
    n_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Compute document-clustered paired bootstrap 95% CIs for patram_markdown minus tesseract/docling."""
    by_key: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    group_keys: list[tuple[str, str, str, str]] = []
    seen_groups: set[tuple[str, str, str, str]] = set()

    for cfg in completed:
        key = (cfg["reader"], cfg["chunker"], cfg["scope"], cfg["retrieval"], cfg["answerer"])
        by_key[key] = cfg
        grp = (cfg["chunker"], cfg["scope"], cfg["retrieval"], cfg["answerer"])
        if grp not in seen_groups:
            seen_groups.add(grp)
            group_keys.append(grp)

    comparisons: list[dict[str, Any]] = []
    for chunker, scope, retrieval, answerer in group_keys:
        primary = by_key.get((PRIMARY_READER, chunker, scope, retrieval, answerer))
        if primary is None:
            continue
        for baseline_reader in BASELINE_READERS:
            baseline = by_key.get((baseline_reader, chunker, scope, retrieval, answerer))
            if baseline is None:
                continue
            cluster_map = {**baseline["doc_by_example_obj"], **primary["doc_by_example_obj"]}
            for metric_name in CLUSTER_BOOTSTRAP_METRICS:
                ci: PairedBootstrapCI = paired_cluster_bootstrap_ci(
                    scores_a=baseline["metrics_obj"].metric_map(metric_name),
                    scores_b=primary["metrics_obj"].metric_map(metric_name),
                    cluster_by_id=cluster_map,
                    metric=metric_name,
                    config_a=baseline["config_name"],
                    config_b=primary["config_name"],
                    n_resamples=n_resamples,
                    seed=seed,
                )
                comparisons.append(ci.to_dict())
    return comparisons


def score_runs_payload(
    runs_payload: Mapping[str, Any],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Recompute the full MMLongBench-Doc table and document-clustered CIs from runs JSON."""
    configs_in = runs_payload.get("configs", [])
    evaluated: list[dict[str, Any]] = []
    all_examples: set[str] = set()
    all_docs: set[str] = set()

    for cfg in configs_in:
        reader = str(cfg["reader"])
        chunker = str(cfg["chunker"])
        scope = str(cfg["scope"])
        retrieval = str(cfg.get("retrieval", "bm25"))
        answerer = str(cfg["answerer"])
        cfg_name = str(cfg.get("config_name") or f"{reader}|{chunker}|{scope}|{retrieval}|{answerer}")
        status = str(cfg.get("status", "ok"))

        if status != "ok":
            evaluated.append({
                "config_name": cfg_name,
                "reader": reader,
                "chunker": chunker,
                "scope": scope,
                "retrieval": retrieval,
                "answerer": answerer,
                "status": "not_run",
                "reason": str(cfg.get("reason", "not run")),
            })
            continue

        rows = cfg.get("rows", [])
        metrics, doc_by_ex = _recompute_config_metrics(rows)
        all_examples.update(doc_by_ex.keys())
        all_docs.update(doc_by_ex.values())
        evaluated.append({
            "config_name": cfg_name,
            "reader": reader,
            "chunker": chunker,
            "scope": scope,
            "retrieval": retrieval,
            "answerer": answerer,
            "status": "ok",
            "metrics": metrics.summary_dict(),
            "metrics_obj": metrics,
            "doc_by_example_obj": doc_by_ex,
        })

    completed = [c for c in evaluated if c["status"] == "ok"]
    comparisons = _build_clustered_comparisons(completed, n_resamples=n_resamples, seed=seed)
    clean_configs = [{k: v for k, v in c.items() if not k.endswith("_obj")} for c in evaluated]
    meta = dict(runs_payload.get("meta", {}))

    return {
        "benchmark": str(meta.get("benchmark", "mmlongbench")),
        "split": str(meta.get("split", "all")),
        "seed": seed,
        "bootstrap_resamples": n_resamples,
        "bootstrap_unit": "document",
        "n_examples": len(all_examples) if all_examples else int(meta.get("n_examples", 0)),
        "n_docs": len(all_docs) if all_docs else int(meta.get("n_docs", 0)),
        "simulated": bool(meta.get("simulated", False)),
        "model_id": str(meta.get("model_id", "unknown")),
        "model_revision": str(meta.get("model_revision", "unknown")),
        "license_note": str(meta.get("license_note", "")),
        "runtime": meta.get("runtime", {}),
        "selection": meta.get("selection", {}),
        "column_provenance": COLUMN_PROVENANCE,
        "configs": clean_configs,
        "bootstrap_comparisons": comparisons,
    }


def _fmt_pct(val: float) -> str:
    return f"{val * 100:5.1f}%"


def format_runs_report_markdown(payload: Mapping[str, Any]) -> str:
    """Format the recomputed public benchmark report as Markdown with provenance notes."""
    lines = [
        f"# Public Benchmark Results: {payload['benchmark']} ({payload['split']})",
        "",
        f"- **Seed**: `{payload['seed']}` | **Examples**: `{payload['n_examples']}` across `{payload['n_docs']}` documents",
        f"- **Model**: `{payload['model_id']}` (revision: `{payload['model_revision']}`)",
        f"- **Simulated outputs**: `{payload['simulated']}`",
        f"- **Bootstrap**: paired, clustered by **{payload.get('bootstrap_unit', 'document')}** "
        f"(resampling whole documents, `{payload.get('bootstrap_resamples', 1000)}` resamples, seed `{payload['seed']}`)",
    ]
    if payload.get("license_note"):
        lines.append(f"- **Licence**: {payload['license_note']}")
    selection = payload.get("selection") or {}
    if selection.get("selection_rule"):
        lines.append(f"- **Selection rule (disclosed bias)**: {selection['selection_rule']}")

    prov = payload.get("column_provenance", COLUMN_PROVENANCE)
    lines.extend([
        "",
        "## Reproducibility and Column Provenance",
        "",
        "- **Recomputed from committed per-question rows**: `R@1`, `R@3`, `R@5`, `MRR` "
        "(from `retrieved_page_ids` and `gold_evidence_pages`), `Cit` (from `cited_page_id`, "
        "`gold_evidence_pages`, `abstained`, and `answerable`), `Abst P/R` (from `abstained` and "
        "`answerable`), and all document-clustered paired bootstrap 95% CIs.",
        "- **Aggregated from frozen per-question scores**: `ANLS` and `EM` (per-question `anls` and `em` "
        "were scored against gold answers during export and frozen because MMLongBench-Doc states no "
        "licence, so gold answer text, question text, and page text are not redistributed).",
    ])
    if prov.get("reason"):
        lines.append(f"- **Note**: {prov['reason']}")

    lines.extend([
        "",
        "## Configuration Matrix",
        "",
        "| Reader | Chunker | Scope | Answerer | Retrieval | Status | ANLS* | EM* | R@1 | R@3 | R@5 | MRR | Cit | Abst P/R |",
        "| --- | --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cfg in payload.get("configs", []):
        if cfg["status"] != "ok":
            reason = str(cfg.get("reason", "not run"))[:45].replace("|", "/")
            lines.append(
                f"| `{cfg['reader']}` | `{cfg['chunker']}` | `{cfg['scope']}` | `{cfg['answerer']}` | "
                f"`{cfg['retrieval']}` | *not run* ({reason}) | - | - | - | - | - | - | - | - |"
            )
            continue
        m = cfg["metrics"]
        ab = m["abstention"]
        ab_str = f"{_fmt_pct(ab['precision'])}/{_fmt_pct(ab['recall'])}" if (ab["tp"] + ab["fp"] + ab["fn"]) > 0 else "n/a"
        lines.append(
            f"| `{cfg['reader']}` | `{cfg['chunker']}` | `{cfg['scope']}` | `{cfg['answerer']}` | "
            f"`{cfg['retrieval']}` | ok | {_fmt_pct(m['anls'])} | {_fmt_pct(m['exact_match'])} | "
            f"{_fmt_pct(m['recall_at_1'])} | {_fmt_pct(m['recall_at_3'])} | {_fmt_pct(m['recall_at_5'])} | "
            f"{_fmt_pct(m['mrr'])} | {_fmt_pct(m['citation_correctness'])} | {ab_str} |"
        )
    lines.append("")
    lines.append("*`ANLS*` and `EM*` are aggregated from frozen per-question scores; all other columns are recomputed directly from the committed rows.*")

    comparisons = payload.get("bootstrap_comparisons", [])
    if comparisons:
        lines.extend([
            "",
            "## Paired Bootstrap 95% CIs (patram_markdown - baseline, clustered by document)",
            "",
            "| Baseline (A) | Treatment (B) | Metric | Mean A | Mean B | Delta (B-A) | 95% CI | Docs | Pairs |",
            "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for c in comparisons:
            n_docs = c.get("n_clusters", "-")
            lines.append(
                f"| `{c['config_a']}` | `{c['config_b']}` | `{c['metric']}` | {_fmt_pct(c['mean_a'])} | "
                f"{_fmt_pct(c['mean_b'])} | {c['delta'] * 100:+5.1f} pp | "
                f"[{c['ci_low'] * 100:+5.1f}, {c['ci_high'] * 100:+5.1f}] pp | {n_docs} | {c['n_pairs']} |"
            )

    return "\n".join(lines) + "\n"


def evaluate_benchmark_runs_file(
    runs_path: Path,
    out_dir: Path,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, Any], Path, Path]:
    """Load a runs JSON file, recompute metrics + clustered CIs, and write mmlongbench.md/.json."""
    raw = json.loads(Path(runs_path).read_text(encoding="utf-8"))
    payload = score_runs_payload(raw, n_resamples=n_resamples, seed=seed)
    md_text = format_runs_report_markdown(payload)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = str(payload.get("benchmark", "mmlongbench")) or "mmlongbench"
    md_path = out_dir / f"{stem}.md"
    json_path = out_dir / f"{stem}.json"
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload, md_path, json_path

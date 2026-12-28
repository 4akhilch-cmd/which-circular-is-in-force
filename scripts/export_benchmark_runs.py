"""Export dataset-free per-question MMLongBench-Doc runs JSON for CPU reproducibility.

Reads the full `mmlongbench_cache.json` (CacheStore with page text and recorded Patram
answers) plus the MMLongBench-Doc examples using the same loader and selection logic as
`scripts/kaggle_mmlongbench.py`, runs CPU scoring via `inforce.benchmarks.score_phase`,
and writes `cache/mmlongbench_runs.json` containing ONLY:
  - example_id, doc_id, ranked retrieved_page_ids, cited_page_id, predicted_answer,
    abstained, gold_evidence_pages, answerable, and per-question scores (anls, em, citation).

Contains NO page text, NO question text, and NO gold answer text.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from inforce.benchmarks.common import BenchmarkExample, BenchmarkPage
from inforce.benchmarks.metrics import unique_ranked_pages
from inforce.benchmarks.mmlongbench import (
    LICENSE_CHECK_NOTE,
    MMLongBenchExample,
    discover_mmlongbench_pages,
    load_mmlongbench_from_json,
    load_mmlongbench_parquet,
    select_smoke_subset,
    select_stratified_docs_under_page_budget,
)
from inforce.benchmarks.runs import find_forbidden_keys, format_page_ref
from inforce.benchmarks.runner import assert_not_simulated_cache
from inforce.benchmarks.score_phase import evaluate_config_from_cache
from inforce.readers.cached import CacheStore

DEFAULT_OUT_PATH = REPO_ROOT / "cache" / "mmlongbench_runs.json"
DEFAULT_READER_ORDER: tuple[str, ...] = ("patram_markdown", "tesseract", "docling")
DEFAULT_EXTRACTIVE_CHUNKERS: tuple[str, ...] = ("fixed", "page", "element")
DEFAULT_ANSWER_CHUNKERS: tuple[str, ...] = ("element",)
DEFAULT_SCOPES: tuple[str, ...] = ("per_doc", "pooled")
DEFAULT_ANSWERERS: tuple[str, ...] = ("extractive_baseline", "patram_vlm")


def _load_examples(data_path: Path | None, cache_path: Path) -> list[MMLongBenchExample]:
    """Load MMLongBench-Doc examples using the same loader as scripts/kaggle_mmlongbench.py."""
    target = data_path
    if target is None:
        candidate = cache_path.parent / "parquet"
        if candidate.is_dir():
            target = candidate
        else:
            raise FileNotFoundError(
                f"No --data-path provided and no parquet directory found at {candidate}. "
                "Pass --data-path pointing to the MMLongBench-Doc parquet directory/file or JSON fixture."
            )
    if target.is_dir() or target.suffix.lower() == ".parquet":
        return load_mmlongbench_parquet(target)
    return load_mmlongbench_from_json(target)


def _infer_pages_from_cache(
    store: CacheStore,
    doc_ids: Sequence[str],
    page_caps: dict[str, int] | None = None,
) -> list[BenchmarkPage]:
    """Reconstruct BenchmarkPage entries from page_id keys recorded in CacheStore."""
    all_page_ids: set[str] = set()
    for bucket in store.records.values():
        all_page_ids.update(bucket.keys())

    pages: list[BenchmarkPage] = []
    caps = page_caps or {}
    for doc_id in doc_ids:
        stem = Path(doc_id).stem
        prefix = f"{stem}_p"
        matched: list[tuple[int, str]] = []
        for pid in all_page_ids:
            if pid.startswith(prefix):
                suffix = pid[len(prefix):]
                if suffix.isdigit():
                    matched.append((int(suffix), pid))
        matched.sort(key=lambda pair: (pair[0], pair[1]))
        cap = caps.get(doc_id)
        if cap is not None and cap > 0:
            matched = matched[:cap]
        for pnum, pid in matched:
            pages.append(BenchmarkPage(doc_id=doc_id, page_id=pid, page_num=pnum, image_path="", title=stem))
    return pages


def _select_examples_and_pages(
    store: CacheStore,
    raw_examples: Sequence[MMLongBenchExample],
    *,
    cache_path: Path,
    selection_manifest: Path | None,
    pages_dir: Path | None,
    max_pages: int | None,
    seed: int,
    smoke: bool,
) -> tuple[list[BenchmarkExample], list[BenchmarkPage], dict[str, Any]]:
    """Select the exact subset of examples and pages matching scripts/kaggle_mmlongbench.py."""
    sel_path = selection_manifest
    if sel_path is None:
        sibling = cache_path.parent / "selection_manifest.json"
        if sibling.is_file():
            sel_path = sibling

    by_id = {ex.example_id: ex for ex in raw_examples}
    sel_meta: dict[str, Any] = dict(store.meta.get("selection", {}))
    page_caps: dict[str, int] = {}

    if sel_path is not None and sel_path.is_file():
        saved = json.loads(sel_path.read_text(encoding="utf-8"))
        chosen_ids = saved.get("selected_example_ids")
        if chosen_ids:
            selected_raw = [by_id[eid] for eid in chosen_ids if eid in by_id]
        else:
            doc_set = set(saved.get("selected_doc_ids", []))
            selected_raw = [ex for ex in raw_examples if ex.doc_id in doc_set]
        if saved.get("smoke"):
            for entry in saved.get("selected_docs", []):
                if "doc_id" in entry and "pages" in entry:
                    page_caps[str(entry["doc_id"])] = int(entry["pages"])
        if not sel_meta:
            sel_meta = {
                k: saved[k]
                for k in (
                    "seed", "smoke", "max_pages", "total_pages", "num_docs",
                    "num_examples", "doc_type_counts", "selection_rule", "selected_doc_ids",
                )
                if k in saved
            }
    elif sel_meta.get("selected_doc_ids"):
        doc_set = set(sel_meta["selected_doc_ids"])
        if sel_meta.get("smoke"):
            cached_pages = _infer_pages_from_cache(store, list(sel_meta["selected_doc_ids"]))
            counts: dict[str, int] = defaultdict(int)
            for pg in cached_pages:
                counts[pg.doc_id] += 1
            subset = select_smoke_subset(
                [ex for ex in raw_examples if ex.doc_id in doc_set],
                page_count_fn=counts.get,
                max_pages=int(sel_meta.get("max_pages", 3)),
                max_questions=int(sel_meta.get("num_examples", 3)),
                seed=int(sel_meta.get("seed", seed)),
            )
            selected_raw = list(subset["selected_examples"])
            for entry in subset.get("selected_docs", []):
                page_caps[str(entry["doc_id"])] = int(entry["pages"])
        else:
            selected_raw = [ex for ex in raw_examples if ex.doc_id in doc_set]
    else:
        all_doc_ids = list(dict.fromkeys(ex.doc_id for ex in raw_examples))
        inferred = _infer_pages_from_cache(store, all_doc_ids)
        counts = defaultdict(int)
        for pg in inferred:
            counts[pg.doc_id] += 1
        if smoke:
            subset = select_smoke_subset(raw_examples, page_count_fn=counts.get, max_pages=3, max_questions=3, seed=seed)
            for entry in subset.get("selected_docs", []):
                page_caps[str(entry["doc_id"])] = int(entry["pages"])
        else:
            budget = max_pages if max_pages is not None else max(sum(counts.values()), 1)
            subset = select_stratified_docs_under_page_budget(
                raw_examples, page_count_fn=counts.get, max_pages=budget, seed=seed
            )
        selected_raw = list(subset["selected_examples"])
        sel_meta = {
            k: subset[k]
            for k in (
                "seed", "smoke", "max_pages", "total_pages", "num_docs",
                "num_examples", "doc_type_counts", "selection_rule", "selected_doc_ids",
            )
            if k in subset
        }

    bench_examples = [ex.to_benchmark_example() for ex in selected_raw]
    ordered_doc_ids = list(dict.fromkeys(ex.doc_id for ex in bench_examples))

    pages: list[BenchmarkPage] = []
    if pages_dir is not None and pages_dir.is_dir():
        discovered = discover_mmlongbench_pages(bench_examples, pages_dir)
        by_doc: dict[str, list[BenchmarkPage]] = defaultdict(list)
        for pg in discovered:
            by_doc[pg.doc_id].append(pg)
        for doc_id in ordered_doc_ids:
            doc_pages = by_doc.get(doc_id, [])
            cap = page_caps.get(doc_id)
            pages.extend(doc_pages[:cap] if (cap is not None and cap > 0) else doc_pages)

    if not pages:
        pages = _infer_pages_from_cache(store, ordered_doc_ids, page_caps=page_caps)

    return bench_examples, pages, sel_meta


def _resolve_readers(store: CacheStore, cli_readers: Sequence[str] | None) -> list[str]:
    if cli_readers:
        return list(dict.fromkeys(cli_readers))
    cfg_readers = store.meta.get("config", {}).get("readers")
    if isinstance(cfg_readers, list) and cfg_readers:
        return [str(r) for r in dict.fromkeys(cfg_readers)]
    available = sorted(store.records.keys())
    ordered = [r for r in DEFAULT_READER_ORDER if r in available]
    ordered.extend(r for r in available if r not in ordered)
    return ordered


def export_benchmark_runs(
    cache_path: Path,
    *,
    data_path: Path | None = None,
    output_path: Path = DEFAULT_OUT_PATH,
    selection_manifest: Path | None = None,
    pages_dir: Path | None = None,
    readers: Sequence[str] | None = None,
    chunkers: Sequence[str] = DEFAULT_EXTRACTIVE_CHUNKERS,
    answer_chunkers: Sequence[str] = DEFAULT_ANSWER_CHUNKERS,
    scopes: Sequence[str] | None = None,
    answerers: Sequence[str] = DEFAULT_ANSWERERS,
    top_k: int = 5,
    max_pages: int | None = None,
    seed: int = 42,
    smoke: bool = False,
) -> dict[str, Any]:
    """Export per-question benchmark runs from a full CacheStore without dataset text."""
    store = CacheStore.load(cache_path)
    assert_not_simulated_cache(store)

    raw_examples = _load_examples(data_path, cache_path)
    bench_examples, pages, sel_meta = _select_examples_and_pages(
        store,
        raw_examples,
        cache_path=cache_path,
        selection_manifest=selection_manifest,
        pages_dir=pages_dir,
        max_pages=max_pages,
        seed=seed,
        smoke=smoke,
    )
    if not bench_examples:
        raise ValueError("No benchmark examples matched the cache/selection.")
    if not pages:
        raise ValueError("No cached pages matched the selected benchmark documents.")

    readers_list = _resolve_readers(store, readers)
    scopes_list = (
        list(scopes)
        if scopes
        else list(store.meta.get("config", {}).get("scopes") or DEFAULT_SCOPES)
    )

    configs_out: list[dict[str, Any]] = []
    for answerer_name in answerers:
        c_list = answer_chunkers if answerer_name == "patram_vlm" else chunkers
        for reader_name in readers_list:
            for chunker_name in c_list:
                for scope in scopes_list:
                    res = evaluate_config_from_cache(
                        store=store,
                        examples=bench_examples,
                        pages=pages,
                        reader_name=reader_name,
                        chunker_name=chunker_name,
                        scope=scope,
                        use_dense=False,
                        answerer_name=answerer_name,
                        top_k=top_k,
                    )
                    if res["status"] != "ok":
                        configs_out.append({
                            "config_name": res["config_name"],
                            "reader": reader_name,
                            "chunker": chunker_name,
                            "scope": scope,
                            "retrieval": res["retrieval"],
                            "answerer": answerer_name,
                            "status": "not_run",
                            "reason": str(res.get("reason", "not run")),
                            "rows": [],
                        })
                        continue

                    pred_by_id = {p.example_id: p for p in res["predictions_obj"]}
                    score_by_id = {s.example_id: s for s in res["metrics_obj"].per_example}
                    rows: list[dict[str, Any]] = []
                    for ex in bench_examples:
                        pred = pred_by_id.get(ex.example_id)
                        sc = score_by_id[ex.example_id]
                        ranked = unique_ranked_pages(pred.retrieved_pages) if pred else []
                        cited_ref = (
                            format_page_ref(pred.citations[0][0], pred.citations[0][1])
                            if (pred and pred.citations)
                            else None
                        )
                        rows.append({
                            "example_id": ex.example_id,
                            "doc_id": ex.doc_id,
                            "retrieved_page_ids": [format_page_ref(d, p) for d, p in ranked],
                            "cited_page_id": cited_ref,
                            "predicted_answer": pred.prediction if pred else "",
                            "abstained": bool(sc.abstained),
                            "gold_evidence_pages": [int(p) for p in ex.evidence_pages],
                            "answerable": not ex.is_unanswerable,
                            "scores": {
                                "anls": round(float(sc.anls), 6),
                                "em": round(float(sc.exact_match), 6),
                                "citation": round(float(sc.citation_correct), 6),
                            },
                        })

                    configs_out.append({
                        "config_name": res["config_name"],
                        "reader": reader_name,
                        "chunker": chunker_name,
                        "scope": scope,
                        "retrieval": res["retrieval"],
                        "answerer": answerer_name,
                        "status": "ok",
                        "rows": rows,
                    })

    payload: dict[str, Any] = {
        "schema_version": 1,
        "meta": {
            "benchmark": str(store.meta.get("benchmark", "mmlongbench")),
            "split": "all",
            "seed": int(store.meta.get("seed", seed)),
            "n_examples": len(bench_examples),
            "n_docs": len({ex.doc_id for ex in bench_examples}),
            "simulated": False,
            "model_id": str(store.meta.get("model_id", "unknown")),
            "model_revision": str(store.meta.get("model_revision", "unknown")),
            "license_note": str(store.meta.get("license_note") or LICENSE_CHECK_NOTE),
            "runtime": dict(store.meta.get("runtime", {})),
            "selection": sel_meta,
            "top_k": top_k,
        },
        "configs": configs_out,
    }

    forbidden_hits = find_forbidden_keys(payload)
    if forbidden_hits:
        raise RuntimeError(
            f"Refusing to write benchmark runs JSON containing forbidden keys: {forbidden_hits[:10]}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(output_path)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export dataset-free cache/mmlongbench_runs.json from a full MMLongBench-Doc cache."
    )
    p.add_argument("--cache", type=Path, required=True, help="Full mmlongbench CacheStore JSON.")
    p.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="MMLongBench-Doc parquet dir/file or JSON/JSONL fixture (defaults to <cache_dir>/parquet).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output path (default: cache/mmlongbench_runs.json).",
    )
    p.add_argument(
        "--selection-manifest",
        type=Path,
        default=None,
        help="Optional selection_manifest.json (defaults to sibling of --cache if present).",
    )
    p.add_argument("--pages-dir", type=Path, default=None, help="Optional pre-rendered PNG directory.")
    p.add_argument("--readers", nargs="+", default=None, help="Reader names to export.")
    p.add_argument("--chunkers", nargs="+", default=list(DEFAULT_EXTRACTIVE_CHUNKERS))
    p.add_argument("--answer-chunkers", nargs="+", default=list(DEFAULT_ANSWER_CHUNKERS))
    p.add_argument("--scopes", nargs="+", choices=["per_doc", "pooled"], default=None)
    p.add_argument("--answerers", nargs="+", default=list(DEFAULT_ANSWERERS))
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-pages", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = export_benchmark_runs(
        cache_path=args.cache,
        data_path=args.data_path,
        output_path=args.output,
        selection_manifest=args.selection_manifest,
        pages_dir=args.pages_dir,
        readers=args.readers,
        chunkers=args.chunkers,
        answer_chunkers=args.answer_chunkers,
        scopes=args.scopes,
        answerers=args.answerers,
        top_k=args.top_k,
        max_pages=args.max_pages,
        seed=args.seed,
        smoke=args.smoke,
    )
    ok_cfgs = sum(1 for c in payload["configs"] if c["status"] == "ok")
    total_cfgs = len(payload["configs"])
    print(
        f"Exported {ok_cfgs}/{total_cfgs} completed config(s) "
        f"({payload['meta']['n_examples']} examples across {payload['meta']['n_docs']} docs) "
        f"to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

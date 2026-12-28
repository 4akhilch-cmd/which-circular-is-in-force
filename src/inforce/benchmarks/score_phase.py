"""CPU cache-only `score` phase: matrix evaluation, bootstrap CIs, and paired Hindi gap."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from inforce.answer.base import Answerer
from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.answer.patram import CachedPatramAnswerer
from inforce.answer.stepped import STEP_STORE, SteppedPatramAnswerer, replay_steps
from inforce.benchmarks.bootstrap import compare_configs_bootstrap
from inforce.benchmarks.common import BenchmarkExample, BenchmarkPage, BenchmarkPrediction
from inforce.benchmarks.failure_analysis import FailureReport, analyze_failures
from inforce.benchmarks.metrics import BenchmarkMetrics, score_benchmark
from inforce.benchmarks.runner import assert_not_simulated_cache, build_page_inputs_from_cache
from inforce.links.chain import SupersessionChain
from inforce.models import CircularMeta
from inforce.readers.base import ModelLoadError
from inforce.readers.cached import CacheStore
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.dense import DEFAULT_DENSE_MODEL, DenseIndex
from inforce.retrieve.retriever import CircularRetriever


def _make_retriever(
    pages: list[PageInput], chunker_name: str, chain: SupersessionChain, use_dense: bool,
    dense_model: str, dense_encoder: Callable[[list[str]], Sequence[Sequence[float]]] | None,
) -> CircularRetriever:
    chunks = get_chunker(chunker_name).chunk(pages)
    if not use_dense:
        return CircularRetriever(chunks=chunks, chain=chain, use_dense=False)
    d_idx = DenseIndex([c.text for c in chunks], model_name=dense_model, encoder=dense_encoder)
    return CircularRetriever(chunks=chunks, chain=chain, use_dense=True, dense_index=d_idx)


def _predict_examples(
    examples: Sequence[BenchmarkExample], by_doc: dict[str, list[PageInput]], all_inputs: list[PageInput],
    chunker_name: str, scope: str, use_dense: bool, dense_model: str,
    dense_encoder: Callable[[list[str]], Sequence[Sequence[float]]] | None, answerer: Answerer, top_k: int,
) -> list[BenchmarkPrediction]:
    chain = SupersessionChain([CircularMeta(d, None, d, tuple(p.page_id for p in plist)) for d, plist in by_doc.items()])
    pooled = _make_retriever(all_inputs, chunker_name, chain, use_dense, dense_model, dense_encoder) if scope == "pooled" else None
    per_doc: dict[str, CircularRetriever] = {}
    preds: list[BenchmarkPrediction] = []
    for ex in examples:
        ret = pooled or per_doc.get(ex.doc_id) or per_doc.setdefault(
            ex.doc_id, _make_retriever(by_doc.get(ex.doc_id, []), chunker_name, chain, use_dense, dense_model, dense_encoder)
        )
        hits = ret.search(ex.question, top_k=top_k, filter_superseded=False)
        res = answerer.answer(ex.question, hits, chain, pages_by_circular=by_doc)
        preds.append(BenchmarkPrediction(
            ex.example_id, res.answer,
            tuple((h.chunk.circular_no, h.chunk.page_num) for h in hits),
            tuple((c.circular_no, c.page_num) for c in res.citations),
            res.is_not_found,
        ))
    return preds


def _resolve_answerer(store: CacheStore, answerer_name: str, config_tag: str) -> Answerer:
    if answerer_name == "extractive_baseline":
        return ExtractiveBaselineAnswerer()
    if answerer_name == "patram_vlm":
        return CachedPatramAnswerer(store, config_tag=config_tag)
    if answerer_name == STEP_STORE:
        return SteppedPatramAnswerer(replay_steps(store))
    raise ValueError(f"Unsupported score-phase answerer '{answerer_name}'.")


def _not_run_row(cfg_name: str, reader: str, chunker: str, scope: str, retrieval: str, reason: str) -> dict[str, Any]:
    return {"config_name": cfg_name, "reader": reader, "chunker": chunker, "scope": scope, "retrieval": retrieval, "status": "not_run", "reason": reason}


def _check_reader_ready(store: CacheStore, reader_name: str, split_pages: Sequence[BenchmarkPage]) -> str | None:
    r_status = store.meta.get("reader_status", {}).get(reader_name, {})
    if r_status.get("status") == "not_run":
        return str(r_status.get("reason", "reader not run"))
    if reader_name not in store.records:
        return f"reader '{reader_name}' missing from cache"
    missing = [p.page_id for p in split_pages if not store.has(reader_name, p.page_id)]
    return f"missing {len(missing)} cached page(s), e.g. {missing[0]}" if missing else None


def evaluate_config_from_cache(
    store: CacheStore, examples: Sequence[BenchmarkExample], pages: Sequence[BenchmarkPage],
    reader_name: str, chunker_name: str, scope: str, use_dense: bool = False,
    dense_model: str = DEFAULT_DENSE_MODEL, dense_encoder: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
    answerer_name: str = "extractive_baseline", top_k: int = 5,
) -> dict[str, Any]:
    """Score one (reader, chunker, scope, dense) config strictly from cached reads."""
    assert_not_simulated_cache(store)
    ret_tag = "bm25+dense_rrf" if use_dense else "bm25"
    cfg_name = f"{reader_name}|{chunker_name}|{scope}|{ret_tag}|{answerer_name}"
    doc_set = {ex.doc_id for ex in examples}
    split_pages = [p for p in pages if p.doc_id in doc_set]
    if err := _check_reader_ready(store, reader_name, split_pages):
        return _not_run_row(cfg_name, reader_name, chunker_name, scope, ret_tag, err)

    all_inputs, by_doc, by_doc_page, _ = build_page_inputs_from_cache(store, reader_name, split_pages)
    t0 = time.perf_counter()
    try:
        answerer = _resolve_answerer(store, answerer_name, config_tag=f"{reader_name}|{chunker_name}|{scope}")
        preds = _predict_examples(examples, by_doc, all_inputs, chunker_name, scope, use_dense, dense_model, dense_encoder, answerer, top_k)
    except (RuntimeError, KeyError, ModelLoadError) as exc:
        return _not_run_row(cfg_name, reader_name, chunker_name, scope, ret_tag, str(exc))

    metrics = score_benchmark(examples, preds)
    failures = analyze_failures(cfg_name, examples, preds, by_doc_page, top_k=top_k)
    return {
        "config_name": cfg_name, "reader": reader_name, "chunker": chunker_name,
        "scope": scope, "retrieval": ret_tag, "answerer": answerer_name,
        "status": "ok", "elapsed_s": round(time.perf_counter() - t0, 4),
        "predictions_obj": preds,
        "metrics_obj": metrics, "metrics": metrics.summary_dict(),
        "failure_report_obj": failures, "failure_summary": failures.stage_counts,
    }


def _build_bootstrap_comparisons(
    completed: list[dict[str, Any]], compare_pairs: Sequence[tuple[str, str]] | None, n_resamples: int, seed: int,
) -> list[dict[str, Any]]:
    by_name: dict[str, BenchmarkMetrics] = {c["config_name"]: c["metrics_obj"] for c in completed}
    pairs = (
        [(a, b) for a, b in compare_pairs if a in by_name and b in by_name]
        if compare_pairs
        else ([(completed[0]["config_name"], row["config_name"]) for row in completed[1:]] if len(completed) >= 2 else [])
    )
    out: list[dict[str, Any]] = []
    for name_a, name_b in pairs:
        cis = compare_configs_bootstrap(name_a, by_name[name_a], name_b, by_name[name_b], n_resamples=n_resamples, seed=seed)
        out.extend(ci.to_dict() for ci in cis)
    return out


def _with_hindi_questions(examples: Sequence[BenchmarkExample], hindi: Mapping[str, str]) -> tuple[list[BenchmarkExample], list[BenchmarkExample]]:
    matched_en = [ex for ex in examples if ex.example_id in hindi]
    matched_hi = [
        BenchmarkExample(ex.example_id, ex.doc_id, hindi[ex.example_id], ex.answers, ex.evidence_pages, ex.stratum, ex.answer_format, ex.is_unanswerable, ex.page_ids)
        for ex in matched_en
    ]
    return matched_en, matched_hi


def _evaluate_hindi_paired_gap(
    store: CacheStore, examples: Sequence[BenchmarkExample], pages: Sequence[BenchmarkPage],
    best_cfg: dict[str, Any] | None, hindi_questions: Mapping[str, str] | None, dense_model: str,
    dense_encoder: Callable[[list[str]], Sequence[Sequence[float]]] | None, top_k: int, n_resamples: int, seed: int,
) -> dict[str, Any]:
    if not hindi_questions:
        return {"status": "not_run", "reason": "No paired Hindi question file provided."}
    if best_cfg is None:
        return {"status": "not_run", "reason": "No completed English configuration available."}
    matched_en, matched_hi = _with_hindi_questions(examples, hindi_questions)
    if not matched_en:
        return {"status": "not_run", "reason": "No example_id overlap between split and Hindi file."}
    use_dense = best_cfg["retrieval"] != "bm25"
    en_res = evaluate_config_from_cache(store, matched_en, pages, best_cfg["reader"], best_cfg["chunker"], best_cfg["scope"], use_dense, dense_model, dense_encoder, best_cfg["answerer"], top_k)
    hi_res = evaluate_config_from_cache(store, matched_hi, pages, best_cfg["reader"], best_cfg["chunker"], best_cfg["scope"], use_dense, dense_model, dense_encoder, best_cfg["answerer"], top_k)
    if en_res["status"] != "ok" or hi_res["status"] != "ok":
        return {"status": "not_run", "reason": hi_res.get("reason", "Hindi evaluation could not run.")}
    gap_cis = compare_configs_bootstrap("english", en_res["metrics_obj"], "hindi", hi_res["metrics_obj"], n_resamples=n_resamples, seed=seed)
    return {
        "status": "ok", "config_name": best_cfg["config_name"],
        "n_paired": len(matched_en), "n_unmatched_english": len(examples) - len(matched_en),
        "english": en_res["metrics"], "hindi": hi_res["metrics"],
        "paired_gap_hi_minus_en": [ci.to_dict() for ci in gap_cis],
    }


def _build_score_payload(
    store: CacheStore, benchmark: str, split: str, seed: int, examples: Sequence[BenchmarkExample],
    cfg_meta: dict[str, Any], clean_rows: list[dict[str, Any]], comparisons: list[dict[str, Any]],
    hindi_gap: dict[str, Any], failure_obj: FailureReport | None, license_note: str,
) -> dict[str, Any]:
    return {
        "benchmark": benchmark, "split": split, "seed": seed,
        "n_examples": len(examples), "n_docs": len({ex.doc_id for ex in examples}),
        "simulated": False, "license_note": license_note,
        "model_id": store.meta.get("model_id", "unknown"),
        "model_revision": store.meta.get("model_revision", "unknown"),
        "prompts": store.meta.get("prompts", {}), "config": cfg_meta,
        "runtime": store.meta.get("runtime", {}),
        "selection": store.meta.get("selection", {}),
        "truncations": store.meta.get("truncations", []),
        "timings": store.meta.get("timings", {}), "failures": store.meta.get("failures", []),
        "configs": clean_rows, "bootstrap_comparisons": comparisons,
        "hindi_paired": hindi_gap, "failure_analysis": failure_obj.to_dict() if failure_obj else None,
    }


def run_score_phase(
    store: CacheStore, examples: Sequence[BenchmarkExample], pages: Sequence[BenchmarkPage],
    benchmark: str, split: str, readers: Sequence[str], chunkers: Sequence[str], scopes: Sequence[str],
    dense_modes: Sequence[bool] = (False,), dense_model: str = DEFAULT_DENSE_MODEL,
    dense_encoder: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
    answerer_name: str = "extractive_baseline", top_k: int = 5, n_resamples: int = 1000,
    seed: int = 42, compare_pairs: Sequence[tuple[str, str]] | None = None,
    hindi_questions: Mapping[str, str] | None = None, license_note: str = "",
) -> tuple[dict[str, Any], FailureReport | None]:
    """Run CPU-only cache scoring across the matrix with CIs, Hindi gap, and failure report."""
    assert_not_simulated_cache(store)
    rows = [
        evaluate_config_from_cache(store, examples, pages, r, c, s, d, dense_model, dense_encoder, answerer_name, top_k)
        for r in readers for c in chunkers for s in scopes for d in dense_modes
    ]
    completed = [r for r in rows if r["status"] == "ok"]
    comparisons = _build_bootstrap_comparisons(completed, compare_pairs, n_resamples=n_resamples, seed=seed)
    best = max(completed, key=lambda r: (r["metrics"]["anls"], r["metrics"]["recall_at_5"])) if completed else None
    hindi_gap = _evaluate_hindi_paired_gap(store, examples, pages, best, hindi_questions, dense_model, dense_encoder, top_k, n_resamples, seed)
    failure_obj: FailureReport | None = best["failure_report_obj"] if best else None
    clean_rows = [{k: v for k, v in r.items() if not k.endswith("_obj")} for r in rows]
    cfg_meta = {
        "readers": list(readers), "chunkers": list(chunkers), "scopes": list(scopes),
        "dense_modes": list(dense_modes), "dense_model": dense_model,
        "answerer": answerer_name, "top_k": top_k, "bootstrap_resamples": n_resamples,
    }
    return _build_score_payload(store, benchmark, split, seed, examples, cfg_meta, clean_rows, comparisons, hindi_gap, failure_obj, license_note), failure_obj

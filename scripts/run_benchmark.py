"""Reproducible two-phase public-benchmark script (`read` on GPU, `score` on CPU cache)."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

from inforce.answer.patram import PatramAnswerer
from inforce.benchmarks.common import (
    BenchmarkExample,
    BenchmarkPage,
    load_manifest,
    load_paired_hindi_questions,
    select_stratified_doc_subset,
    split_dev_test_by_document,
    write_manifest,
)
from inforce.benchmarks.failure_analysis import format_failure_report_markdown
from inforce.benchmarks.mmlongbench import (
    LICENSE_CHECK_NOTE,
    discover_mmlongbench_pages,
    load_mmlongbench_from_hf,
    load_mmlongbench_from_json,
    load_mmlongbench_parquet,
)
from inforce.benchmarks.mp_docvqa import (
    MP_DOCVQA_LICENSE_NOTE,
    load_mp_docvqa_from_hf,
    load_mp_docvqa_from_json,
    load_mp_docvqa_parquet,
)
from inforce.benchmarks.report import format_benchmark_markdown
from inforce.benchmarks.runner import (
    build_benchmark_readers,
    record_patram_answers_for_benchmark,
    resolve_model_revision,
    run_read_phase,
)
from inforce.benchmarks.score_phase import run_score_phase
from inforce.readers.cached import CacheStore
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader
from inforce.retrieve.dense import DEFAULT_DENSE_MODEL

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dataset(args: argparse.Namespace) -> tuple[list[BenchmarkExample], list[BenchmarkPage], str]:
    if args.benchmark == "mmlongbench":
        if args.data_path is None:
            raw = load_mmlongbench_from_hf()
        elif args.data_path.is_dir() or args.data_path.suffix.lower() == ".parquet":
            raw = load_mmlongbench_parquet(args.data_path)
        else:
            raw = load_mmlongbench_from_json(args.data_path)
        examples = [ex.to_benchmark_example() for ex in raw]
        pages = discover_mmlongbench_pages(examples, args.pages_dir) if args.pages_dir else []
        return examples, pages, LICENSE_CHECK_NOTE

    pages_dir = args.pages_dir or (REPO_ROOT / "cache" / "mp_docvqa_pages")
    if args.data_path is None:
        examples, pages = load_mp_docvqa_from_hf(pages_dir=pages_dir, split="validation")
    elif args.data_path.is_dir() or args.data_path.suffix.lower() == ".parquet":
        examples, pages = load_mp_docvqa_parquet(args.data_path, pages_dir=pages_dir)
    else:
        examples, pages = load_mp_docvqa_from_json(args.data_path, pages_dir=pages_dir)
    return examples, pages, MP_DOCVQA_LICENSE_NOTE


def _select_and_split(
    args: argparse.Namespace,
    examples: list[BenchmarkExample],
    license_note: str,
) -> tuple[list[BenchmarkExample], list[BenchmarkExample]]:
    if args.manifest and args.manifest.exists() and args.phase == "score":
        mf = load_manifest(args.manifest)
        by_id = {ex.example_id: ex for ex in examples}
        dev = [by_id[eid] for eid in mf["example_ids"]["dev"] if eid in by_id]
        test = [by_id[eid] for eid in mf["example_ids"]["test"] if eid in by_id]
        return dev, test

    subset = select_stratified_doc_subset(examples, limit_docs=args.limit_docs, seed=args.seed)
    dev, test = split_dev_test_by_document(subset, dev_ratio=args.dev_ratio, seed=args.seed)
    if args.manifest:
        write_manifest(
            args.manifest,
            benchmark=args.benchmark,
            seed=args.seed,
            dev_examples=dev,
            test_examples=test,
            extra={"limit_docs": args.limit_docs, "dev_ratio": args.dev_ratio, "license_note": license_note},
        )
    return dev, test


def _pick_split(split_name: str, dev: list[BenchmarkExample], test: list[BenchmarkExample]) -> list[BenchmarkExample]:
    if split_name == "dev":
        return dev
    if split_name == "test":
        return test
    return dev + test


def _parse_compare_pairs(raw_pairs: list[str] | None) -> list[tuple[str, str]] | None:
    if not raw_pairs:
        return None
    pairs: list[tuple[str, str]] = []
    for item in raw_pairs:
        if "::" not in item:
            raise ValueError(f"--compare expects 'CONFIG_A::CONFIG_B', got '{item}'")
        a, b = item.split("::", 1)
        pairs.append((a.strip(), b.strip()))
    return pairs


def _execute_read(args: argparse.Namespace, examples: list[BenchmarkExample], pages: list[BenchmarkPage]) -> int:
    doc_ids = {ex.doc_id for ex in examples}
    target_pages = [p for p in pages if p.doc_id in doc_ids]
    revision = resolve_model_revision(args.model_id, args.model_revision)
    readers = build_benchmark_readers(
        args.readers,
        model_id=args.model_id,
        tesseract_lang=args.tesseract_lang,
        torch_dtype=args.torch_dtype,
        max_new_tokens=args.max_new_tokens,
    )
    try:
        stats = run_read_phase(
            readers=readers,
            pages=target_pages,
            cache_path=args.cache,
            benchmark=args.benchmark,
            seed=args.seed,
            model_id=args.model_id,
            model_revision=revision,
            config={
                "readers": args.readers,
                "limit_docs": args.limit_docs,
                "dev_ratio": args.dev_ratio,
                "torch_dtype": args.torch_dtype,
                "max_new_tokens": args.max_new_tokens,
            },
            overwrite=args.overwrite,
        )
        print(f"Read phase done: {json.dumps(stats)}")
        if args.record_answers:
            store = CacheStore.load(args.cache)
            answerer = PatramAnswerer(
                model_id=args.model_id,
                torch_dtype=args.torch_dtype,
                share_model=True,
            )
            for r_name in args.readers:
                if r_name not in store.records:
                    continue
                for c_name in args.chunkers:
                    for scope in args.scopes:
                        a_stats = record_patram_answers_for_benchmark(
                            answerer, store, args.cache, examples, target_pages,
                            r_name, c_name, scope, top_k=args.top_k, overwrite=args.overwrite,
                        )
                        print(f"Recorded answers ({r_name}|{c_name}|{scope}): {a_stats}")
    finally:
        PatramReader.release_shared_models()
        gc.collect()
    return 0


def _execute_score(
    args: argparse.Namespace,
    examples: list[BenchmarkExample],
    pages: list[BenchmarkPage],
    license_note: str,
) -> int:
    if not args.cache.exists():
        raise FileNotFoundError(f"Cache file not found for score phase: {args.cache}")
    store = CacheStore.load(args.cache)
    hindi = load_paired_hindi_questions(args.hindi_questions) if args.hindi_questions else None
    dense_modes = (False, True) if args.dense else (False,)
    payload, failure_obj = run_score_phase(
        store, examples, pages, args.benchmark, args.split, args.readers, args.chunkers,
        args.scopes, dense_modes, args.dense_model, None, args.answerer, args.top_k,
        args.bootstrap_resamples, args.seed, _parse_compare_pairs(args.compare), hindi, license_note,
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or f"{args.benchmark}_{args.split}"
    json_path = args.results_dir / f"{prefix}.json"
    md_path = args.results_dir / f"{prefix}.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(format_benchmark_markdown(payload, failure_obj), encoding="utf-8")
    if failure_obj is not None:
        (args.results_dir / f"{prefix}_failures.md").write_text(
            format_failure_report_markdown(failure_obj, max_rows=500) + "\n", encoding="utf-8"
        )
    print(f"Wrote {json_path} and {md_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Two-phase public-benchmark evaluation runner.")
    p.add_argument("--phase", choices=["read", "score"], required=True)
    p.add_argument("--benchmark", choices=["mmlongbench", "mp_docvqa"], required=True)
    p.add_argument("--data-path", type=Path, default=None, help="Local JSON/JSONL/parquet path.")
    p.add_argument("--pages-dir", type=Path, default=None, help="Page PNG directory.")
    p.add_argument("--cache", type=Path, required=True, help="JSON cache path.")
    p.add_argument("--manifest", type=Path, default=None, help="Manifest JSON path for subset/split IDs.")
    p.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    p.add_argument("--prefix", type=str, default=None)
    p.add_argument("--split", choices=["dev", "test", "all"], default="test")
    p.add_argument("--limit-docs", type=int, default=None)
    p.add_argument("--dev-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--readers", nargs="+", default=["patram_markdown", "patram_ocr", "patram_json", "docling", "tesseract"])
    p.add_argument("--chunkers", nargs="+", default=["fixed", "page", "element"])
    p.add_argument("--scopes", nargs="+", choices=["per_doc", "pooled"], default=["per_doc", "pooled"])
    p.add_argument("--dense", action="store_true", help="Also evaluate BM25 + dense (bge-m3) RRF.")
    p.add_argument("--dense-model", type=str, default=DEFAULT_DENSE_MODEL)
    p.add_argument("--answerer", choices=["extractive_baseline", "patram_vlm"], default="extractive_baseline")
    p.add_argument("--record-answers", action="store_true")
    p.add_argument("--hindi-questions", type=Path, default=None)
    p.add_argument("--model-id", "--model-dir", dest="model_id", type=str, default=DEFAULT_PATRAM_MODEL)
    p.add_argument("--model-revision", type=str, default=None)
    p.add_argument("--torch-dtype", type=str, default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--tesseract-lang", type=str, default="eng")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--bootstrap-resamples", type=int, default=1000)
    p.add_argument("--compare", nargs="*", default=None, help="Pairs 'CONFIG_A::CONFIG_B' for bootstrap CI.")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    examples, pages, license_note = _load_dataset(args)
    dev, test = _select_and_split(args, examples, license_note)
    chosen = _pick_split(args.split, dev, test)
    if args.phase == "read":
        return _execute_read(args, chosen, pages)
    return _execute_score(args, chosen, pages, license_note)


if __name__ == "__main__":
    raise SystemExit(main())

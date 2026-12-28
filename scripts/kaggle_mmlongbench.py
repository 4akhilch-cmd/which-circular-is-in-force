"""Resumable Kaggle T4x2 runner for MMLongBench-Doc (`yubo2333/MMLongBench-Doc`).

End-to-end entry point designed for a 12-hour Kaggle GPU session:
1. Downloads `data/train-*.parquet` and ONLY the selected PDFs from `documents/` via
   `huggingface_hub` (locating paths dynamically, never hardcoded).
2. Selects whole documents with a fixed seed, stratified by `doc_type`, preferring
   shorter documents under `--max-pages` (default 600; records the disclosed bias),
   or `--smoke` (1 short document, <=3 pages, <=3 questions).
3. Renders selected PDF pages with `pypdfium2` (skips already-rendered PNGs).
4. Runs `read` phase for `patram_markdown` FIRST (finishes before anything else),
   then `tesseract` and `docling`, saving after every page.
5. Records `PatramAnswerer` outputs for completed readers (`per_doc` and `pooled`).
6. Runs CPU-only `score` phase (`per_doc` and `pooled`) and writes JSON + Markdown
   reports under `--work-dir` (default `/kaggle/working/mmlongbench`).
7. Stops cleanly before `--max-hours` (default 11.0) so a later run resumes cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from inforce.answer.base import Answerer
from inforce.answer.patram import PatramAnswerer
from inforce.benchmarks.common import (
    BenchmarkExample,
    BenchmarkPage,
    split_dev_test_by_document,
    write_manifest,
)
from inforce.benchmarks.failure_analysis import format_failure_report_markdown
from inforce.benchmarks.mmlongbench import (
    DATASET_ID,
    LICENSE_CHECK_NOTE,
    MMLongBenchExample,
    discover_mmlongbench_pages,
    load_mmlongbench_from_json,
    load_mmlongbench_parquet,
    match_pdf_by_name,
    select_smoke_subset,
    select_stratified_docs_under_page_budget,
)
from inforce.benchmarks.report import format_benchmark_markdown
from inforce.benchmarks.runner import (
    build_benchmark_readers,
    record_patram_answers_for_benchmark,
    resolve_model_revision,
    run_read_phase,
)
from inforce.benchmarks.score_phase import run_score_phase
from inforce.readers.base import ModelLoadError, Reader
from inforce.readers.cached import CacheStore
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader
from inforce.retrieve.dense import DEFAULT_DENSE_MODEL

DEFAULT_WORK_DIR = Path("/kaggle/working/mmlongbench")
DEFAULT_MAX_PAGES = 600
DEFAULT_MAX_HOURS = 11.0
DEFAULT_DTYPE = "float16"
DEFAULT_MAX_NEW_TOKENS = 1536
DEFAULT_ANSWER_MAX_NEW_TOKENS = 128
DEFAULT_RENDER_DPI = 150


def _resolve_hf_token(explicit_token: str | None = None) -> str | None:
    return (
        explicit_token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or None
    )


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _seed_from_resume_source(resume_from: Path | None, work_dir: Path, cache_path: Path, sel_path: Path) -> None:
    """Copy cache/selection manifest from a read-only previous run dir (e.g. /kaggle/input/...)."""
    if resume_from is None or not resume_from.exists():
        return
    if resume_from.is_file():
        if not cache_path.exists():
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resume_from, cache_path)
            print(f"[RESUME] Copied cache from {resume_from} -> {cache_path}")
        sibling_sel = resume_from.parent / "selection_manifest.json"
        if sibling_sel.exists() and not sel_path.exists():
            shutil.copy2(sibling_sel, sel_path)
            print(f"[RESUME] Copied selection manifest from {sibling_sel} -> {sel_path}")
        return

    src_cache = resume_from / "mmlongbench_cache.json"
    if src_cache.exists() and not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_cache, cache_path)
        print(f"[RESUME] Copied cache from {src_cache} -> {cache_path}")
    src_sel = resume_from / "selection_manifest.json"
    if src_sel.exists() and not sel_path.exists():
        sel_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_sel, sel_path)
        print(f"[RESUME] Copied selection manifest from {src_sel} -> {sel_path}")
    src_pages = resume_from / "pages"
    dst_pages = work_dir / "pages"
    if src_pages.is_dir() and not dst_pages.exists():
        dst_pages.mkdir(parents=True, exist_ok=True)
        copied = 0
        for img in src_pages.glob("*.png"):
            target = dst_pages / img.name
            if not target.exists():
                shutil.copy2(img, target)
                copied += 1
        if copied:
            print(f"[RESUME] Copied {copied} pre-rendered page PNG(s) from {src_pages}")


def download_hf_parquet(dataset_id: str, parquet_dir: Path, token: str | None = None) -> Path:
    """Download `data/train-*.parquet` shards from Hugging Face via `huggingface_hub`."""
    try:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Downloading from Hugging Face requires `huggingface_hub`.") from exc

    parquet_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(parquet_dir.rglob("train-*.parquet")) or sorted(parquet_dir.rglob("*.parquet"))
    if existing:
        return parquet_dir

    api = HfApi(token=token)
    entries = list(api.list_repo_tree(dataset_id, repo_type="dataset", path_in_repo="data", recursive=True))
    parquet_paths = sorted(
        e.path for e in entries
        if getattr(e, "path", "").endswith(".parquet") and Path(e.path).name.startswith("train-")
    )
    if not parquet_paths:
        parquet_paths = sorted(e.path for e in entries if getattr(e, "path", "").endswith(".parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files found under data/ in HF dataset '{dataset_id}'.")

    for repo_path in parquet_paths:
        hf_hub_download(
            repo_id=dataset_id,
            repo_type="dataset",
            filename=repo_path,
            local_dir=str(parquet_dir),
            token=token,
        )
    return parquet_dir


def list_hf_document_pdfs(dataset_id: str, token: str | None = None) -> dict[str, tuple[str, int]]:
    """List PDF files under `documents/` in the HF dataset repo without downloading them."""
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Listing HF dataset PDFs requires `huggingface_hub`.") from exc

    api = HfApi(token=token)
    entries = list(api.list_repo_tree(dataset_id, repo_type="dataset", path_in_repo="documents", recursive=True))
    pdf_map: dict[str, tuple[str, int]] = {}
    for entry in entries:
        rpath = str(getattr(entry, "path", ""))
        if rpath.lower().endswith(".pdf"):
            size = int(getattr(entry, "size", 0) or 0)
            pdf_map[Path(rpath).name] = (rpath, size)
    return pdf_map


def download_hf_pdf(dataset_id: str, repo_path: str, pdfs_dir: Path, token: str | None = None) -> Path:
    """Download a single PDF from the HF dataset repo into `pdfs_dir`."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Downloading PDFs requires `huggingface_hub`.") from exc

    pdfs_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=dataset_id,
        repo_type="dataset",
        filename=repo_path,
        local_dir=str(pdfs_dir),
        token=token,
    )
    return Path(downloaded)


def index_local_pdfs(pdfs_dir: Path) -> dict[str, tuple[Path, int]]:
    """Index local PDF files recursively by filename -> (Path, size_bytes)."""
    if not pdfs_dir.exists():
        return {}
    out: dict[str, tuple[Path, int]] = {}
    for p in sorted(pdfs_dir.rglob("*.pdf")):
        if p.is_file():
            out[p.name] = (p, p.stat().st_size)
    return out


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return the exact page count of a PDF using `pypdfium2`."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Inspecting/rendering PDFs requires `pypdfium2`: pip install pypdfium2") from exc

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(doc)
    finally:
        doc.close()


def render_pdf_pages(
    pdf_path: Path,
    out_dir: Path,
    doc_id: str,
    dpi: int = DEFAULT_RENDER_DPI,
    max_pages: int | None = None,
    deadline_monotonic: float | None = None,
) -> tuple[list[BenchmarkPage], bool]:
    """Render PDF pages to PNG via `pypdfium2`, skipping already-rendered pages."""
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Rendering PDFs requires `pypdfium2`: pip install pypdfium2") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(doc_id).stem
    scale = dpi / 72.0
    pages: list[BenchmarkPage] = []
    stopped_early = False

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        n_total = len(doc)
        limit = min(n_total, max_pages) if max_pages is not None else n_total
        for page_idx in range(limit):
            page_num = page_idx + 1
            page_id = f"{stem}_p{page_num:04d}"
            img_path = out_dir / f"{page_id}.png"
            if not img_path.exists():
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    stopped_early = True
                    break
                page = doc[page_idx]
                try:
                    bitmap = page.render(scale=scale)
                    pil_img = bitmap.to_pil()
                    try:
                        tmp_img = out_dir / f".{page_id}.tmp.png"
                        pil_img.convert("RGB").save(tmp_img, format="PNG")
                        tmp_img.replace(img_path)
                    finally:
                        pil_img.close()
                finally:
                    page.close()
            pages.append(BenchmarkPage(doc_id, page_id, page_num, str(img_path), stem))
    finally:
        doc.close()
    return pages, stopped_early


def _load_examples(args: argparse.Namespace, work_dir: Path, token: str | None) -> list[MMLongBenchExample]:
    if args.data_path is not None:
        if args.data_path.is_dir() or args.data_path.suffix.lower() == ".parquet":
            return load_mmlongbench_parquet(args.data_path)
        return load_mmlongbench_from_json(args.data_path)
    parquet_dir = download_hf_parquet(args.dataset_id, work_dir / "parquet", token=token)
    return load_mmlongbench_parquet(parquet_dir)


def _try_reload_selection(
    sel_path: Path,
    examples: Sequence[MMLongBenchExample],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    if not sel_path.exists() or args.reselect:
        return None
    saved = json.loads(sel_path.read_text(encoding="utf-8"))
    if (
        saved.get("seed") != args.seed
        or saved.get("max_pages") != (3 if args.smoke else args.max_pages)
        or bool(saved.get("smoke", False)) != bool(args.smoke)
    ):
        return None
    by_id = {ex.example_id: ex for ex in examples}
    chosen_ids = saved.get("selected_example_ids")
    if chosen_ids:
        saved["selected_examples"] = [by_id[eid] for eid in chosen_ids if eid in by_id]
    else:
        doc_set = set(saved.get("selected_doc_ids", []))
        saved["selected_examples"] = [ex for ex in examples if ex.doc_id in doc_set]
    return saved


def _select_and_prepare_pages(
    args: argparse.Namespace,
    examples: Sequence[MMLongBenchExample],
    work_dir: Path,
    token: str | None,
    gpu_deadline: float,
    page_count_override: Callable[[str], int | None] | None = None,
) -> tuple[dict[str, Any], list[BenchmarkExample], list[BenchmarkPage], bool]:
    sel_path = work_dir / "selection_manifest.json"
    pages_dir = args.pages_dir if args.pages_dir is not None else (work_dir / "pages")
    pdfs_dir = args.pdfs_dir if args.pdfs_dir is not None else (work_dir / "pdfs")
    using_pre_rendered = args.pages_dir is not None and args.pdfs_dir is None
    using_local_pdfs = args.pdfs_dir is not None

    local_pdf_index = index_local_pdfs(pdfs_dir) if using_local_pdfs else {}
    hf_pdf_index: dict[str, tuple[str, int]] | None = None

    def _get_hf_pdf_index() -> dict[str, tuple[str, int]]:
        nonlocal hf_pdf_index
        if hf_pdf_index is None:
            hf_pdf_index = list_hf_document_pdfs(args.dataset_id, token=token)
        return hf_pdf_index

    pre_pages_by_doc: dict[str, list[BenchmarkPage]] = {}
    if using_pre_rendered:
        for pg in discover_mmlongbench_pages(examples, pages_dir):
            pre_pages_by_doc.setdefault(pg.doc_id, []).append(pg)

    downloaded_pdfs: dict[str, Path] = {}

    def _resolve_pdf_path(doc_id: str) -> Path | None:
        if doc_id in downloaded_pdfs and downloaded_pdfs[doc_id].exists():
            return downloaded_pdfs[doc_id]
        if using_local_pdfs:
            matched = match_pdf_by_name(doc_id, local_pdf_index)
            return matched[1][0] if matched else None
        matched = match_pdf_by_name(doc_id, _get_hf_pdf_index())
        if not matched:
            return None
        repo_path, _ = matched[1]
        local_candidate = pdfs_dir / repo_path
        if local_candidate.exists():
            downloaded_pdfs[doc_id] = local_candidate
            return local_candidate
        pdf_path = download_hf_pdf(args.dataset_id, repo_path, pdfs_dir, token=token)
        downloaded_pdfs[doc_id] = pdf_path
        return pdf_path

    def _count_pages(doc_id: str) -> int | None:
        if page_count_override is not None:
            return page_count_override(doc_id)
        if using_pre_rendered:
            n = len(pre_pages_by_doc.get(doc_id, []))
            return n if n > 0 else None
        pdf_path = _resolve_pdf_path(doc_id)
        if pdf_path is None:
            return None
        return get_pdf_page_count(pdf_path)

    selection = _try_reload_selection(sel_path, examples, args)
    if selection is None:
        size_hints: dict[str, int] = {}
        if using_local_pdfs:
            for ex in examples:
                if ex.doc_id not in size_hints:
                    m = match_pdf_by_name(ex.doc_id, local_pdf_index)
                    if m:
                        size_hints[ex.doc_id] = int(m[1][1])
        elif not using_pre_rendered:
            idx_map = _get_hf_pdf_index()
            for ex in examples:
                if ex.doc_id not in size_hints:
                    m = match_pdf_by_name(ex.doc_id, idx_map)
                    if m:
                        size_hints[ex.doc_id] = int(m[1][1])
        if args.smoke:
            selection = select_smoke_subset(
                examples,
                page_count_fn=_count_pages,
                max_pages=3,
                max_questions=3,
                seed=args.seed,
                size_hint_by_doc=size_hints,
            )
        else:
            selection = select_stratified_docs_under_page_budget(
                examples,
                page_count_fn=_count_pages,
                max_pages=args.max_pages,
                seed=args.seed,
                size_hint_by_doc=size_hints,
            )
            selection["smoke"] = False
            # Remove rejected PDFs downloaded from HF to conserve /kaggle/working disk
            if not using_local_pdfs and not using_pre_rendered:
                selected_set = set(selection["selected_doc_ids"])
                for doc_id, ppath in list(downloaded_pdfs.items()):
                    if doc_id not in selected_set and ppath.exists():
                        try:
                            ppath.unlink()
                        except OSError:
                            pass

        sel_to_save = {k: v for k, v in selection.items() if k != "selected_examples"}
        sel_to_save["selected_example_ids"] = [ex.example_id for ex in selection["selected_examples"]]
        _atomic_write_json(sel_path, sel_to_save)

    bench_examples = [ex.to_benchmark_example() for ex in selection["selected_examples"]]

    # Write standard document-level dev/test split manifest alongside selection manifest
    dev_ex, test_ex = split_dev_test_by_document(bench_examples, dev_ratio=args.dev_ratio, seed=args.seed)
    write_manifest(
        work_dir / "split_manifest.json",
        benchmark="mmlongbench",
        seed=args.seed,
        dev_examples=dev_ex,
        test_examples=test_ex,
        extra={
            "max_pages": selection["max_pages"],
            "total_pages": selection["total_pages"],
            "selection_rule": selection["selection_rule"],
            "smoke": bool(args.smoke),
            "license_note": LICENSE_CHECK_NOTE,
        },
    )

    # Render or collect pages for every selected doc (skip PDF download if PNGs already cached)
    existing_pages_by_doc: dict[str, list[BenchmarkPage]] = {}
    if pages_dir.exists():
        for pg in discover_mmlongbench_pages(bench_examples, pages_dir):
            existing_pages_by_doc.setdefault(pg.doc_id, []).append(pg)

    pages: list[BenchmarkPage] = []
    stopped_early = False
    for doc_entry in selection["selected_docs"]:
        doc_id = str(doc_entry["doc_id"])
        expected_pages = int(doc_entry["pages"])
        page_cap = expected_pages if args.smoke else None
        if using_pre_rendered:
            doc_pages = pre_pages_by_doc.get(doc_id, [])
            pages.extend(doc_pages[:page_cap] if page_cap is not None else doc_pages)
            continue
        cached_pngs = existing_pages_by_doc.get(doc_id, [])
        if len(cached_pngs) >= expected_pages and expected_pages > 0:
            pages.extend(cached_pngs[:expected_pages])
            continue
        pdf_path = _resolve_pdf_path(doc_id)
        if pdf_path is None:
            raise FileNotFoundError(f"Selected PDF not found for doc_id='{doc_id}'.")
        doc_pages, render_stopped = render_pdf_pages(
            pdf_path,
            out_dir=pages_dir,
            doc_id=doc_id,
            dpi=args.render_dpi,
            max_pages=page_cap,
            deadline_monotonic=gpu_deadline,
        )
        pages.extend(doc_pages)
        if render_stopped:
            stopped_early = True
            break

    return selection, bench_examples, pages, stopped_early


def _attach_run_metadata(
    cache_path: Path,
    selection: Mapping[str, Any],
    runtime_meta: Mapping[str, Any],
) -> None:
    store = CacheStore.load(cache_path) if cache_path.exists() else CacheStore()
    store.meta["simulated"] = False
    store.meta["license_note"] = LICENSE_CHECK_NOTE
    store.meta["runtime"] = dict(runtime_meta)
    store.meta["selection"] = {
        "seed": selection["seed"],
        "smoke": bool(selection.get("smoke", False)),
        "max_pages": selection["max_pages"],
        "total_pages": selection["total_pages"],
        "num_docs": selection["num_docs"],
        "num_examples": selection["num_examples"],
        "doc_type_counts": selection.get("doc_type_counts", {}),
        "selection_rule": selection["selection_rule"],
        "selected_doc_ids": selection["selected_doc_ids"],
    }
    store.save(cache_path)


def _score_and_write_outputs(
    store: CacheStore,
    examples: Sequence[BenchmarkExample],
    pages: Sequence[BenchmarkPage],
    args: argparse.Namespace,
    results_dir: Path,
    readers_list: Sequence[str],
    answerer_name: str,
    chunkers_list: Sequence[str],
    prefix: str,
) -> dict[str, str]:
    dense_modes = (False, True) if (args.dense and answerer_name == "extractive_baseline") else (False,)
    payload, failure_obj = run_score_phase(
        store=store,
        examples=examples,
        pages=pages,
        benchmark="mmlongbench",
        split="all",
        readers=readers_list,
        chunkers=chunkers_list,
        scopes=args.scopes,
        dense_modes=dense_modes,
        dense_model=args.dense_model,
        dense_encoder=None,
        answerer_name=answerer_name,
        top_k=args.top_k,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
        compare_pairs=None,
        hindi_questions=None,
        license_note=LICENSE_CHECK_NOTE,
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{prefix}.json"
    md_path = results_dir / f"{prefix}.md"
    _atomic_write_json(json_path, payload)
    md_path.write_text(format_benchmark_markdown(payload, failure_obj), encoding="utf-8")
    written = {"json": str(json_path), "md": str(md_path)}
    if failure_obj is not None:
        fail_path = results_dir / f"{prefix}_failures.md"
        fail_path.write_text(format_failure_report_markdown(failure_obj, max_rows=500) + "\n", encoding="utf-8")
        written["failures_md"] = str(fail_path)
    return written


def run_pipeline(
    args: argparse.Namespace,
    *,
    readers_override: Mapping[str, Reader] | None = None,
    answerer_override: Answerer | None = None,
    page_count_override: Callable[[str], int | None] | None = None,
) -> dict[str, Any]:
    """Execute the full resumable MMLongBench-Doc Kaggle pipeline and return run summary."""
    start_mono = time.monotonic()
    budget_s = max(0.0, float(args.max_hours) * 3600.0)
    score_buffer_s = min(600.0, budget_s * 0.05) if budget_s > 0 else 0.0
    gpu_deadline = start_mono + max(0.0, budget_s - score_buffer_s)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / "mmlongbench_cache.json"
    sel_path = work_dir / "selection_manifest.json"
    results_dir = work_dir / "results"
    state_path = work_dir / "run_state.json"

    _seed_from_resume_source(args.resume_from, work_dir, cache_path, sel_path)
    token = _resolve_hf_token(args.hf_token)
    revision = resolve_model_revision(args.model_id, args.model_revision)

    runtime_meta: dict[str, Any] = {
        "torch_dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
        "answer_max_new_tokens": args.answer_max_new_tokens,
        "device_map": args.device_map,
        "render_dpi": args.render_dpi,
        "max_hours": args.max_hours,
        "max_pages": 3 if args.smoke else args.max_pages,
        "smoke": bool(args.smoke),
    }

    print(f"[INFO] {LICENSE_CHECK_NOTE}")
    raw_examples = _load_examples(args, work_dir, token)
    print(f"[INFO] Loaded {len(raw_examples)} rows across {len({e.doc_id for e in raw_examples})} documents.")

    selection, bench_examples, pages, render_stopped = _select_and_prepare_pages(
        args,
        raw_examples,
        work_dir,
        token,
        gpu_deadline,
        page_count_override=page_count_override,
    )
    print(
        f"[INFO] Selected {selection['num_docs']} doc(s), {len(pages)} page(s), "
        f"{len(bench_examples)} question(s). Rule: {selection['selection_rule']}"
    )
    _attach_run_metadata(cache_path, selection, runtime_meta)

    def _log_progress(reader_name: str, done: int, total: int, page_id: str, page_s: float) -> None:
        rem_h = max(0.0, (gpu_deadline - time.monotonic()) / 3600.0)
        if done == 1 or done == total or done % 10 == 0 or args.smoke:
            print(f"[READ] {reader_name} [{done}/{total}] page={page_id} {page_s:.2f}s (budget left: {rem_h:.2f}h)")

    def _get_reader(name: str) -> Reader:
        if readers_override is not None and name in readers_override:
            return readers_override[name]
        return build_benchmark_readers(
            [name],
            model_id=args.model_id,
            tesseract_lang=args.tesseract_lang,
            torch_dtype=args.dtype,
            max_new_tokens=args.max_new_tokens,
            device_map=args.device_map,
        )[0]

    read_stats: dict[str, Any] = {}
    stopped_early = render_stopped

    # Phase 1: Finish patram_markdown FIRST before anything else
    ordered_readers = list(dict.fromkeys(["patram_markdown", *args.secondary_readers]))
    primary_reader_name = "patram_markdown"
    if not stopped_early:
        try:
            primary_reader = _get_reader(primary_reader_name)
            p_stats = run_read_phase(
                readers=[primary_reader],
                pages=pages,
                cache_path=cache_path,
                benchmark="mmlongbench",
                seed=args.seed,
                model_id=args.model_id,
                model_revision=revision,
                config={**runtime_meta, "readers": ordered_readers, "scopes": args.scopes},
                overwrite=args.overwrite,
                deadline_monotonic=gpu_deadline,
                progress_callback=_log_progress,
            )
            read_stats.update(p_stats)
            if p_stats.get(primary_reader_name, {}).get("stopped_early"):
                stopped_early = True
                print("[STOP] Time budget reached during patram_markdown read phase.")
        finally:
            # The reader instance holds its own reference to the weights: drop it too, or the
            # answerer loads a second copy and gets offloaded to CPU ("meta tensor" errors).
            primary_reader = None
            gc.collect()
            PatramReader.release_shared_models()

    # Phase 2: Secondary readers (tesseract, docling) only AFTER patram_markdown completes
    if not stopped_early:
        for r_name in args.secondary_readers:
            if r_name == primary_reader_name:
                continue
            if time.monotonic() >= gpu_deadline:
                stopped_early = True
                print(f"[STOP] Time budget reached before reader '{r_name}'.")
                break
            sec_reader = _get_reader(r_name)
            s_stats = run_read_phase(
                readers=[sec_reader],
                pages=pages,
                cache_path=cache_path,
                benchmark="mmlongbench",
                seed=args.seed,
                model_id=args.model_id,
                model_revision=revision,
                config={**runtime_meta, "readers": ordered_readers, "scopes": args.scopes},
                overwrite=args.overwrite,
                deadline_monotonic=gpu_deadline,
                progress_callback=_log_progress,
            )
            read_stats.update(s_stats)
            if s_stats.get(r_name, {}).get("stopped_early"):
                stopped_early = True
                print(f"[STOP] Time budget reached during reader '{r_name}'.")
                break

    # Phase 3: Record Patram answers for completed readers (patram_markdown first)
    answer_stats: dict[str, dict[str, int]] = {}
    if not stopped_early and not args.skip_answers:
        store = CacheStore.load(cache_path)
        # Failed answers are retried on resume, so their old failure notes are dropped.
        failures = store.meta.get("failures", [])
        store.meta["failures"] = [f for f in failures if f.get("stage") != "answer_record"]
        store.save(cache_path)
        answerer: Answerer = (
            answerer_override
            if answerer_override is not None
            else PatramAnswerer(
                model_id=args.model_id,
                max_new_tokens=args.answer_max_new_tokens,
                device_map=args.device_map,
                torch_dtype=args.dtype,
                share_model=True,
            )
        )
        ans_reader_order = [r for r in ("patram_markdown", "docling", "tesseract") if r in ordered_readers]
        try:
            for r_name in ans_reader_order:
                if stopped_early:
                    break
                if r_name not in store.records:
                    continue
                for c_name in args.answer_chunkers:
                    if stopped_early:
                        break
                    for scope in args.scopes:
                        if time.monotonic() >= gpu_deadline:
                            stopped_early = True
                            print(f"[STOP] Time budget reached before answers ({r_name}|{c_name}|{scope}).")
                            break
                        a_stat = record_patram_answers_for_benchmark(
                            answerer=answerer,
                            store=store,
                            cache_path=cache_path,
                            examples=bench_examples,
                            pages=pages,
                            reader_name=r_name,
                            chunker_name=c_name,
                            scope=scope,
                            top_k=args.top_k,
                            overwrite=args.overwrite,
                            deadline_monotonic=gpu_deadline,
                        )
                        tag = f"{r_name}|{c_name}|{scope}"
                        answer_stats[tag] = a_stat
                        print(f"[ANSWER] {tag}: {a_stat}")
                        if a_stat.get("stopped_early"):
                            stopped_early = True
                            print(f"[STOP] Time budget reached during answers ({tag}).")
                            break
        except (ModelLoadError, RuntimeError) as exc:
            store.meta.setdefault("failures", []).append({"stage": "answer_load", "error": str(exc)})
            store.save(cache_path)
            print(f"[WARN] PatramAnswerer unavailable: {exc}")
        finally:
            PatramReader.release_shared_models()
            gc.collect()

    # Phase 4: Score everything available in cache (CPU-only)
    store = CacheStore.load(cache_path)
    prefix_base = "mmlongbench_smoke" if args.smoke else "mmlongbench"
    result_files: dict[str, dict[str, str]] = {}
    if pages and bench_examples:
        result_files["extractive_baseline"] = _score_and_write_outputs(
            store, bench_examples, pages, args, results_dir,
            readers_list=ordered_readers,
            answerer_name="extractive_baseline",
            chunkers_list=args.chunkers,
            prefix=f"{prefix_base}_extractive",
        )
        result_files["patram_vlm"] = _score_and_write_outputs(
            store, bench_examples, pages, args, results_dir,
            readers_list=ordered_readers,
            answerer_name="patram_vlm",
            chunkers_list=args.answer_chunkers,
            prefix=f"{prefix_base}_patram_vlm",
        )

    elapsed_hours = round((time.monotonic() - start_mono) / 3600.0, 4)
    summary = {
        "benchmark": "mmlongbench",
        "dataset_id": args.dataset_id,
        "smoke": bool(args.smoke),
        "stopped_early": stopped_early,
        "elapsed_hours": elapsed_hours,
        "max_hours": args.max_hours,
        "runtime": runtime_meta,
        "selection": store.meta.get("selection", {}),
        "read_stats": read_stats,
        "answer_stats": answer_stats,
        "reader_status": store.meta.get("reader_status", {}),
        "timings": store.meta.get("timings", {}),
        "truncation_count": len(store.meta.get("truncations", [])),
        "failure_count": len(store.meta.get("failures", [])),
        "cache_path": str(cache_path),
        "result_files": result_files,
    }
    _atomic_write_json(state_path, summary)
    print(
        f"[DONE] elapsed={elapsed_hours:.3f}h stopped_early={stopped_early} "
        f"truncations={summary['truncation_count']} state={state_path}"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Resumable Kaggle T4x2 runner for MMLongBench-Doc (yubo2333/MMLongBench-Doc)."
    )
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--resume-from", type=Path, default=None, help="Previous run dir or cache JSON to resume from.")
    p.add_argument("--dataset-id", type=str, default=DATASET_ID)
    p.add_argument("--hf-token", type=str, default=None, help="HF token (falls back to HF_TOKEN env var).")
    p.add_argument("--data-path", type=Path, default=None, help="Optional local parquet or JSON/JSONL fixture.")
    p.add_argument("--pdfs-dir", type=Path, default=None, help="Optional local PDFs directory (offline mode).")
    p.add_argument("--pages-dir", type=Path, default=None, help="Optional pre-rendered PNG directory.")
    p.add_argument("--model-id", "--model-dir", dest="model_id", type=str, default=DEFAULT_PATRAM_MODEL)
    p.add_argument("--model-revision", type=str, default=None)
    p.add_argument("--dtype", type=str, default=DEFAULT_DTYPE, choices=["float16", "bfloat16", "float32", "auto"])
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--answer-max-new-tokens", type=int, default=DEFAULT_ANSWER_MAX_NEW_TOKENS)
    p.add_argument("--render-dpi", type=int, default=DEFAULT_RENDER_DPI)
    p.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    p.add_argument("--max-hours", type=float, default=DEFAULT_MAX_HOURS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dev-ratio", type=float, default=0.5)
    p.add_argument("--secondary-readers", nargs="*", default=["tesseract", "docling"])
    p.add_argument("--chunkers", nargs="+", default=["fixed", "page", "element"])
    p.add_argument("--answer-chunkers", nargs="+", default=["element"])
    p.add_argument("--scopes", nargs="+", choices=["per_doc", "pooled"], default=["per_doc", "pooled"])
    p.add_argument("--dense", action="store_true", help="Also score BM25 + dense RRF.")
    p.add_argument("--dense-model", type=str, default=DEFAULT_DENSE_MODEL)
    p.add_argument("--tesseract-lang", type=str, default="eng")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--bootstrap-resamples", type=int, default=1000)
    p.add_argument("--smoke", action="store_true", help="Run 1 short doc, 3 pages, 3 questions end to end.")
    p.add_argument("--skip-answers", action="store_true", help="Skip PatramAnswerer recording phase.")
    p.add_argument("--reselect", action="store_true", help="Ignore existing selection_manifest.json and reselect.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite cached reads/answers.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_pipeline(args)
    if args.smoke and not args.skip_answers:
        stats = summary.get("answer_stats", {}).values()
        if not stats or any(s["errors"] for s in stats):
            print("[FAIL] Smoke test: Patram answers were not recorded cleanly.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

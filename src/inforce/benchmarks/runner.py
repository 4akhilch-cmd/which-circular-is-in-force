"""GPU/reader `read` phase (resumable, raw output recording) and cache guards."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from inforce.answer.base import Answerer
from inforce.answer.patram import make_answer_cache_key
from inforce.benchmarks.common import BenchmarkExample, BenchmarkPage
from inforce.links.chain import SupersessionChain
from inforce.models import CircularMeta
from inforce.readers.base import ModelLoadError, Reader
from inforce.readers.cached import CacheStore
from inforce.readers.docling import DoclingReader
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader
from inforce.readers.tesseract import TesseractReader
from inforce.readers.text_layer import TextLayerReader
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.retriever import CircularRetriever


def assert_not_simulated_cache(store: CacheStore) -> None:
    """Refuse any simulated cache so simulated outputs never enter real results."""
    if store.meta.get("simulated") is True:
        raise ValueError("Refusing to score simulated cache in real benchmark results.")
    sim_readers = [r for r in store.reader_names() if r.startswith(("demo_sim_", "simulated_"))]
    if sim_readers:
        raise ValueError(f"Refusing cache containing simulated readers: {sim_readers}")


def resolve_model_revision(model_id: str, explicit_revision: str | None = None) -> str:
    """Resolve a reproducible model revision string from CLI arg or local model dir."""
    if explicit_revision:
        return explicit_revision
    path = Path(model_id)
    if not path.exists():
        return "unspecified"
    cfg = path / "config.json"
    if cfg.exists():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        if rev := (data.get("_commit_hash") or data.get("model_revision")):
            return str(rev)
    head = path / ".git" / "HEAD"
    return head.read_text(encoding="utf-8").strip() if head.exists() else f"local:{path.name}"


def build_benchmark_readers(
    names: Sequence[str],
    model_id: str = DEFAULT_PATRAM_MODEL,
    tesseract_lang: str = "eng",
    torch_dtype: str = "auto",
    max_new_tokens: int = 2048,
    device_map: str = "auto",
) -> list[Reader]:
    """Instantiate requested real readers (no simulated readers allowed)."""
    readers: list[Reader] = []
    for name in names:
        if name in {"patram_ocr", "patram_markdown", "patram_json"}:
            readers.append(
                PatramReader(
                    mode=name.split("_", 1)[1],
                    model_id=model_id,
                    max_new_tokens=max_new_tokens,
                    device_map=device_map,
                    torch_dtype=torch_dtype,
                    share_model=True,
                )
            )
        elif name == "docling":
            readers.append(DoclingReader())
        elif name == "tesseract":
            readers.append(TesseractReader(lang=tesseract_lang, preprocess=True))
        elif name == "text_layer":
            readers.append(TextLayerReader())
        else:
            raise ValueError(f"Unsupported benchmark reader '{name}'.")
    return readers


def build_page_inputs_from_cache(
    store: CacheStore,
    reader_name: str,
    pages: Sequence[BenchmarkPage],
) -> tuple[list[PageInput], dict[str, list[PageInput]], dict[tuple[str, int], str], list[str]]:
    """Build PageInput lists from cached reads and report any missing page IDs."""
    all_inputs: list[PageInput] = []
    by_doc: dict[str, list[PageInput]] = {}
    by_doc_page: dict[tuple[str, int], str] = {}
    missing: list[str] = []
    for page in pages:
        pt = store.get(reader_name, page.page_id)
        if pt is None:
            missing.append(page.page_id)
            continue
        inp = PageInput(page.doc_id, page.page_id, page.page_num, pt.text, page.image_path, page.title)
        all_inputs.append(inp)
        by_doc.setdefault(page.doc_id, []).append(inp)
        by_doc_page[(page.doc_id, page.page_num)] = pt.text
    return all_inputs, by_doc, by_doc_page, missing


def _load_or_init_cache(cache_path: Path, meta_updates: Mapping[str, Any]) -> CacheStore:
    store = CacheStore.load(cache_path) if cache_path.exists() else CacheStore()
    assert_not_simulated_cache(store)
    store.meta.update(meta_updates)
    store.meta["simulated"] = False
    for key, default in (
        ("reader_status", {}),
        ("timings", {}),
        ("failures", []),
        ("prompts", {}),
        ("truncations", []),
    ):
        store.meta.setdefault(key, default)
    return store


def _try_load_reader(reader: Reader, store: CacheStore) -> bool:
    if not hasattr(reader, "load"):
        return True
    try:
        reader.load()
        return True
    except (ModelLoadError, ImportError, RuntimeError) as exc:
        store.meta["reader_status"][reader.name] = {"status": "not_run", "reason": str(exc)}
        return False


def _record_truncation(store: CacheStore, entry: dict[str, Any]) -> None:
    truncs = store.meta.setdefault("truncations", [])
    key = (entry.get("stage"), entry.get("reader"), entry.get("page_id"), entry.get("example_id"))
    for idx, existing in enumerate(truncs):
        ekey = (existing.get("stage"), existing.get("reader"), existing.get("page_id"), existing.get("example_id"))
        if ekey == key:
            truncs[idx] = entry
            return
    truncs.append(entry)


def _read_page_entry(
    reader: Reader,
    page: BenchmarkPage,
    store: CacheStore,
    cache_path: Path,
    model_revision: str,
) -> tuple[str, float, bool]:
    p0 = time.perf_counter()
    try:
        pt = reader.read(page.image_path, page_id=page.page_id)
        elapsed = round(time.perf_counter() - p0, 4)
        pt.metadata["raw_output"] = pt.text
        pt.metadata["elapsed_s"] = elapsed
        pt.metadata["model_revision"] = model_revision
        truncated = bool(pt.metadata.get("truncated", False))
        if truncated:
            _record_truncation(
                store,
                {
                    "stage": "read",
                    "reader": reader.name,
                    "page_id": page.page_id,
                    "generated_tokens": pt.metadata.get("generated_tokens"),
                    "max_new_tokens": pt.metadata.get("max_new_tokens"),
                },
            )
        store.put(pt)
        store.save(cache_path)
        return "ok", elapsed, truncated
    except (ModelLoadError, ImportError) as exc:
        store.meta["reader_status"][reader.name] = {"status": "not_run", "reason": str(exc)}
        store.save(cache_path)
        return "not_run", round(time.perf_counter() - p0, 4), False
    except Exception as exc:  # noqa: BLE001
        store.meta["failures"].append({"stage": "read", "reader": reader.name, "page_id": page.page_id, "error": str(exc)})
        store.save(cache_path)
        return "error", round(time.perf_counter() - p0, 4), False


def _read_single_reader(
    reader: Reader,
    pages: Sequence[BenchmarkPage],
    store: CacheStore,
    cache_path: Path,
    model_revision: str,
    overwrite: bool,
    deadline_monotonic: float | None = None,
    progress_callback: Callable[[str, int, int, str, float], None] | None = None,
) -> dict[str, Any]:
    pending = [p for p in pages if overwrite or not store.has(reader.name, p.page_id)]
    skipped = len(pages) - len(pending)
    if not pending:
        store.meta["reader_status"][reader.name] = {"status": "ok", "reason": "cached", "pages": len(pages)}
        return {"recorded": 0, "skipped": skipped, "errors": 0, "truncations": 0, "elapsed_s": 0.0, "stopped_early": False}
    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
        store.meta["reader_status"][reader.name] = {
            "status": "partial",
            "pages": skipped,
            "total_pages": len(pages),
            "reason": "time_budget_reached",
        }
        store.save(cache_path)
        return {"recorded": 0, "skipped": skipped, "errors": 0, "truncations": 0, "elapsed_s": 0.0, "stopped_early": True}
    if not _try_load_reader(reader, store):
        store.save(cache_path)
        return {"recorded": 0, "skipped": 0, "errors": 0, "truncations": 0, "status": "not_run", "stopped_early": False}
    if hasattr(reader, "prompt"):
        store.meta["prompts"][reader.name] = getattr(reader, "prompt")
    t0 = time.perf_counter()
    recorded = errors = truncations = 0
    stopped_early = False
    for idx, page in enumerate(pending, start=1):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            stopped_early = True
            break
        outcome, page_s, truncated = _read_page_entry(reader, page, store, cache_path, model_revision)
        if outcome == "not_run":
            return {"recorded": recorded, "skipped": skipped, "errors": errors, "truncations": truncations, "status": "not_run", "stopped_early": False}
        recorded += int(outcome == "ok")
        errors += int(outcome == "error")
        truncations += int(truncated)
        if progress_callback is not None:
            progress_callback(reader.name, skipped + idx, len(pages), page.page_id, page_s)
    elapsed = round(time.perf_counter() - t0, 4)
    avg_s = round(elapsed / recorded, 4) if recorded > 0 else 0.0
    if stopped_early:
        store.meta["reader_status"][reader.name] = {
            "status": "partial",
            "pages": skipped + recorded,
            "total_pages": len(pages),
            "reason": "time_budget_reached",
        }
    else:
        store.meta["reader_status"][reader.name] = {"status": "ok", "pages": len(pages) - errors, "total_pages": len(pages)}
    store.meta["timings"][f"read:{reader.name}"] = round(float(store.meta["timings"].get(f"read:{reader.name}", 0.0)) + elapsed, 4)
    if recorded > 0:
        store.meta["timings"][f"read_avg_s_per_page:{reader.name}"] = avg_s
    store.save(cache_path)
    return {
        "recorded": recorded,
        "skipped": skipped,
        "errors": errors,
        "truncations": truncations,
        "elapsed_s": elapsed,
        "avg_s_per_page": avg_s,
        "stopped_early": stopped_early,
    }


def run_read_phase(
    readers: Sequence[Reader],
    pages: Sequence[BenchmarkPage],
    cache_path: Path,
    benchmark: str,
    seed: int,
    model_id: str,
    model_revision: str,
    config: Mapping[str, Any],
    overwrite: bool = False,
    deadline_monotonic: float | None = None,
    progress_callback: Callable[[str, int, int, str, float], None] | None = None,
) -> dict[str, Any]:
    """Run readers resumably over benchmark pages, persisting raw outputs and metadata."""
    meta = {"benchmark": benchmark, "seed": seed, "model_id": model_id, "model_revision": model_revision, "config": dict(config)}
    store = _load_or_init_cache(cache_path, meta)
    stats: dict[str, Any] = {}
    for reader in readers:
        r_stats = _read_single_reader(
            reader,
            pages,
            store,
            cache_path,
            model_revision,
            overwrite,
            deadline_monotonic=deadline_monotonic,
            progress_callback=progress_callback,
        )
        stats[reader.name] = r_stats
        if r_stats.get("stopped_early"):
            break
    store.save(cache_path)
    return stats


def _record_one_answer(
    answerer: Answerer, store: CacheStore, cache_path: Path, ex: BenchmarkExample,
    hits: list[Any], chain: SupersessionChain, by_doc: dict[str, list[PageInput]], key: str, pid: str,
) -> str:
    try:
        t0 = time.perf_counter()
        res = answerer.answer(ex.question, hits, chain, pages_by_circular=by_doc)
        rec: dict[str, Any] = {
            "example_id": ex.example_id,
            "page_id": pid,
            "raw_answer": res.answer,
            "is_not_found": res.is_not_found,
            "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        gen_meta = getattr(answerer, "last_generation_meta", None)
        if isinstance(gen_meta, Mapping) and gen_meta:
            rec.update(gen_meta)
            if gen_meta.get("truncated"):
                _record_truncation(
                    store,
                    {
                        "stage": "answer_record",
                        "reader": answerer.name,
                        "page_id": pid,
                        "example_id": ex.example_id,
                        "generated_tokens": gen_meta.get("generated_tokens"),
                        "max_new_tokens": gen_meta.get("max_new_tokens"),
                    },
                )
        store.put_answer(answerer.name, key, rec)
        store.save(cache_path)
        return "recorded"
    except ModelLoadError:
        raise
    except Exception as exc:  # noqa: BLE001
        store.meta.setdefault("failures", []).append({"stage": "answer_record", "example_id": ex.example_id, "error": str(exc)})
        store.save(cache_path)
        return "errors"


MAX_ERRORS_IN_A_ROW = 10


def record_patram_answers_for_benchmark(
    answerer: Answerer, store: CacheStore, cache_path: Path, examples: Sequence[BenchmarkExample],
    pages: Sequence[BenchmarkPage], reader_name: str, chunker_name: str, scope: str, top_k: int = 5,
    overwrite: bool = False, deadline_monotonic: float | None = None,
) -> dict[str, int]:
    """Resumably record PatramAnswerer raw outputs into CacheStore during `read` phase."""
    assert_not_simulated_cache(store)
    all_inputs, by_doc, _, missing = build_page_inputs_from_cache(store, reader_name, pages)
    if missing or not all_inputs:
        return {"recorded": 0, "skipped": 0, "errors": 0}
    chain = SupersessionChain([CircularMeta(d, None, d, tuple(p.page_id for p in plist)) for d, plist in by_doc.items()])
    chunker = get_chunker(chunker_name)
    pooled = CircularRetriever(chunks=chunker.chunk(all_inputs), chain=chain) if scope == "pooled" else None
    per_doc: dict[str, CircularRetriever] = {}
    tag = f"{reader_name}|{chunker_name}|{scope}"
    stats, loaded = {"recorded": 0, "skipped": 0, "errors": 0}, False
    errors_in_a_row = 0
    for ex in examples:
        ret = pooled or per_doc.setdefault(ex.doc_id, CircularRetriever(chunks=chunker.chunk(by_doc.get(ex.doc_id, [])), chain=chain))
        hits = ret.search(ex.question, top_k=top_k, filter_superseded=False)
        pid = hits[0].chunk.page_id if hits else "__no_hit__"
        key = make_answer_cache_key(ex.question, pid, config_tag=tag)
        if not overwrite and store.has_answer(answerer.name, key):
            stats["skipped"] += 1
            continue
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            stats["stopped_early"] = 1
            store.save(cache_path)
            break
        if hits and not loaded and hasattr(answerer, "load"):
            answerer.load()
            loaded = True
        outcome = _record_one_answer(answerer, store, cache_path, ex, hits, chain, by_doc, key, pid)
        stats[outcome] += 1
        errors_in_a_row = errors_in_a_row + 1 if outcome == "errors" else 0
        if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            raise RuntimeError(f"Stopped after {errors_in_a_row} answer errors in a row: see failures")
    return stats

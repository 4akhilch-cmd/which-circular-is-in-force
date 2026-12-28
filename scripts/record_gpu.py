"""Resumable GPU/CPU recorder for readers, PatramAnswerer, and MMLongBench-Doc subsets.

Run on a GPU machine needing only this repository plus a local Patram model directory
(or HF model ID) to record real Patram reads, PatramAnswerer outputs, and optional
MMLongBench-Doc document subsets into resumable JSON replay caches.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from inforce.answer.base import Answerer, extract_as_of_date
from inforce.answer.patram import PatramAnswerer, make_answer_cache_key
from inforce.benchmarks.mmlongbench import (
    LICENSE_CHECK_NOTE,
    MMLongBenchExample,
    load_mmlongbench_from_hf,
    load_mmlongbench_from_json,
    select_document_subset,
)
from inforce.eval.runner import _read_pages_from_cache, load_corpus_and_questions
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain
from inforce.models import CircularMeta, Question
from inforce.readers.base import ModelLoadError, Reader
from inforce.readers.cached import CachedReader, CacheStore
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader
from inforce.readers.tesseract import TesseractReader
from inforce.readers.text_layer import TextLayerReader
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.retriever import CircularRetriever
from inforce.synth.generator import generate_synthetic_corpus

REPO_ROOT = Path(__file__).resolve().parent.parent


def build_readers(names: list[str], model_id: str, tesseract_lang: str = "eng") -> list[Reader]:
    """Instantiate requested real readers lazily (sharing one Patram GPU instance)."""
    readers: list[Reader] = []
    for name in names:
        if name in {"patram_ocr", "patram_markdown", "patram_json", "patram_html"}:
            readers.append(PatramReader(mode=name.split("_", 1)[1], model_id=model_id, share_model=True))
        elif name == "tesseract":
            readers.append(TesseractReader(lang=tesseract_lang, preprocess=True))
        elif name == "text_layer":
            readers.append(TextLayerReader())
        else:
            raise ValueError(f"Unknown reader '{name}'.")
    return readers


def ensure_corpus_ready(corpus_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Load corpus.json, generating the deterministic synthetic corpus if absent."""
    corpus_json = corpus_dir / "corpus.json"
    if not corpus_json.exists():
        print(f"Generating deterministic synthetic corpus (seed={seed}) in {corpus_dir} ...")
        return generate_synthetic_corpus(corpus_dir, seed=seed, render_images=True)
    return json.loads(corpus_json.read_text(encoding="utf-8"))


def record_pages(
    readers: list[Reader],
    pages: list[dict[str, Any]],
    corpus_dir: Path,
    cache_path: Path,
    overwrite: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    """Run readers over pages with atomic checkpointing and fail-fast model loading."""
    store = CacheStore.load(cache_path) if cache_path.exists() else CacheStore()
    store.meta["simulated"] = False
    store.meta["corpus_dir"] = str(corpus_dir)

    target_pages = pages[:limit] if limit is not None else pages
    total = len(target_pages)
    stats = {"recorded": 0, "skipped": 0, "errors": 0}

    for reader in readers:
        pending = [p for p in target_pages if overwrite or not store.has(reader.name, str(p["page_id"]))]
        if not pending:
            stats["skipped"] += total
            continue
        if hasattr(reader, "load"):
            reader.load()

        for idx, page in enumerate(target_pages, start=1):
            page_id = str(page["page_id"])
            if not overwrite and store.has(reader.name, page_id):
                stats["skipped"] += 1
                continue
            img_path = Path(page["image_path"])
            if not img_path.is_absolute():
                img_path = corpus_dir / img_path
            kwargs: dict[str, Any] = {"page_id": page_id}
            if "pdf_path" in page:
                pdf_p = Path(page["pdf_path"])
                kwargs["pdf_path"] = pdf_p if pdf_p.is_absolute() else corpus_dir / pdf_p
                kwargs["page_index"] = int(page.get("page_num", 1)) - 1
            try:
                result = reader.read(img_path, **kwargs)
            except ModelLoadError:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] reader={reader.name} [{idx}/{total}] page={page_id}: {exc}")
                stats["errors"] += 1
                continue
            store.put(result)
            store.save(cache_path)
            stats["recorded"] += 1
            print(f"[OK] reader={reader.name} [{idx}/{total}] page={page_id}")

    return stats


def record_answers(
    answerer: Answerer,
    corpus: dict[str, Any],
    questions: list[Question],
    corpus_dir: Path,
    cache_path: Path,
    reader_names: list[str],
    chunkers: list[str] = ["table"],
    filter_modes: tuple[bool, ...] = (True,),
    top_k: int = 5,
    overwrite: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    """Resumably record PatramAnswerer outputs into CacheStore.answers with atomic saves."""
    store = CacheStore.load(cache_path)
    target_qs = questions[:limit] if limit is not None else questions
    stats = {"recorded": 0, "skipped": 0, "errors": 0}
    loaded = False

    for r_name in reader_names:
        if r_name not in store.records:
            continue
        reader = CachedReader(store, reader_name=r_name)
        chain, pages_by_cno, all_pages = _read_pages_from_cache(corpus, corpus_dir, reader)
        for c_name in chunkers:
            retriever = CircularRetriever(chunks=get_chunker(c_name).chunk(all_pages), chain=chain)
            for filt in filter_modes:
                tag = f"{r_name}|{c_name}|{'on' if filt else 'off'}"
                for q in target_qs:
                    as_of = extract_as_of_date(q.question)
                    asked = to_english_query(q.question)[0]
                    hits = retriever.search(asked, top_k=top_k, as_of=as_of, filter_superseded=filt)
                    page_id = hits[0].chunk.page_id if hits else "__no_hit__"
                    key = make_answer_cache_key(q.question, page_id, config_tag=tag)
                    if not overwrite and store.has_answer(answerer.name, key):
                        stats["skipped"] += 1
                        continue
                    if hits and not loaded and hasattr(answerer, "load"):
                        answerer.load()
                        loaded = True
                    try:
                        res = answerer.answer(
                            q.question, hits, chain, as_of=as_of, pages_by_circular=pages_by_cno
                        )
                    except ModelLoadError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        print(f"[ERROR] answerer={answerer.name} q={q.question_id}: {exc}")
                        stats["errors"] += 1
                        continue
                    store.put_answer(
                        answerer.name,
                        key,
                        {
                            "question_id": q.question_id,
                            "page_id": page_id,
                            "raw_answer": res.answer,
                            "is_not_found": res.is_not_found,
                            "replaced_value": res.replaced_value,
                            "replaced_citation": asdict(res.replaced_citation) if res.replaced_citation else None,
                        },
                    )
                    store.save(cache_path)
                    stats["recorded"] += 1
    return stats


def record_benchmark_subset(
    examples: list[MMLongBenchExample],
    pages_dir: Path,
    readers: list[Reader],
    answerer: Answerer,
    cache_path: Path,
    limit_docs: int | None = None,
    seed: int = 42,
    chunker_name: str = "page",
    top_k: int = 5,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Resumably record reader pages + PatramAnswerer outputs for a MMLongBench-Doc subset."""
    subset = select_document_subset(examples, limit=limit_docs, seed=seed)
    doc_ids = sorted({ex.doc_id for ex in subset})
    pages: list[dict[str, Any]] = []
    for doc_id in doc_ids:
        stem = Path(doc_id).stem
        candidates = sorted(pages_dir.glob(f"{stem}_p*.png")) or sorted((pages_dir / stem).glob("*.png"))
        for idx, img in enumerate(candidates, start=1):
            pages.append({
                "doc_id": doc_id,
                "page_id": f"{stem}_p{idx:02d}",
                "page_num": idx,
                "image_path": str(img),
            })

    page_stats = record_pages(readers, pages, pages_dir, cache_path, overwrite=overwrite)
    store = CacheStore.load(cache_path)
    store.meta["benchmark"] = "MMLongBench-Doc"
    store.meta["benchmark_seed"] = seed
    store.meta["benchmark_limit_docs"] = limit_docs
    store.meta["license_note"] = LICENSE_CHECK_NOTE
    store.save(cache_path)

    ans_stats = {"recorded": 0, "skipped": 0, "errors": 0}
    if not readers or not pages:
        return {"pages": page_stats, "answers": ans_stats, "num_docs": len(doc_ids), "num_examples": len(subset)}

    primary_reader = readers[0].name
    all_inputs: list[PageInput] = []
    pages_by_doc: dict[str, list[PageInput]] = {}
    for p in pages:
        pt = store.get(primary_reader, p["page_id"])
        if pt is None:
            continue
        inp = PageInput(p["doc_id"], p["page_id"], int(p["page_num"]), pt.text, p["image_path"])
        all_inputs.append(inp)
        pages_by_doc.setdefault(p["doc_id"], []).append(inp)

    metas = [CircularMeta(d, None, "", tuple(p.page_id for p in plist)) for d, plist in pages_by_doc.items()]
    chain = SupersessionChain(metas)
    chunker = get_chunker(chunker_name)
    loaded = False

    for ex in subset:
        doc_pages = pages_by_doc.get(ex.doc_id, [])
        retriever = CircularRetriever(chunks=chunker.chunk(doc_pages), chain=chain)
        hits = retriever.search(ex.question, top_k=top_k, filter_superseded=False)
        page_id = hits[0].chunk.page_id if hits else "__no_hit__"
        key = make_answer_cache_key(ex.question, page_id, config_tag=f"mmlongbench|{primary_reader}")
        if not overwrite and store.has_answer(answerer.name, key):
            ans_stats["skipped"] += 1
            continue
        if hits and not loaded and hasattr(answerer, "load"):
            answerer.load()
            loaded = True
        try:
            res = answerer.answer(ex.question, hits, chain, pages_by_circular=pages_by_doc)
        except ModelLoadError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] benchmark answer ex={ex.example_id}: {exc}")
            ans_stats["errors"] += 1
            continue
        store.put_answer(
            answerer.name,
            key,
            {
                "example_id": ex.example_id,
                "doc_id": ex.doc_id,
                "page_id": page_id,
                "raw_answer": res.answer,
                "is_not_found": res.is_not_found,
                "retrieved_pages": [[h.chunk.circular_no, h.chunk.page_num] for h in hits],
            },
        )
        store.save(cache_path)
        ans_stats["recorded"] += 1

    return {"pages": page_stats, "answers": ans_stats, "num_docs": len(doc_ids), "num_examples": len(subset)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record real Patram reads, answers, and benchmark subsets.")
    parser.add_argument("--corpus", type=Path, default=REPO_ROOT / "synth_corpus")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "cache" / "recorded_cache.json")
    parser.add_argument("--readers", nargs="+", default=["patram_ocr", "patram_markdown", "patram_json", "tesseract"])
    parser.add_argument("--model-dir", "--model-id", dest="model_id", type=str, default=DEFAULT_PATRAM_MODEL)
    parser.add_argument("--tesseract-lang", type=str, default="eng")
    parser.add_argument("--record-answers", action="store_true", help="Also record PatramAnswerer outputs.")
    parser.add_argument("--answer-chunkers", nargs="+", default=["table"])
    parser.add_argument("--benchmark", choices=["mmlongbench"], default=None)
    parser.add_argument("--benchmark-file", type=Path, default=None, help="Local MMLongBench JSON/JSONL file.")
    parser.add_argument("--benchmark-pages-dir", type=Path, default=None, help="Directory of rendered benchmark PNGs.")
    parser.add_argument("--benchmark-limit", type=int, default=10, help="Document-level subset limit.")
    parser.add_argument("--benchmark-output", type=Path, default=REPO_ROOT / "cache" / "mmlongbench_cache.json")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    readers = build_readers(args.readers, model_id=args.model_id, tesseract_lang=args.tesseract_lang)
    answerer = PatramAnswerer(model_id=args.model_id, share_model=True)
    errors = 0
    try:
        if args.benchmark == "mmlongbench":
            print(LICENSE_CHECK_NOTE)
            if args.benchmark_pages_dir is None:
                raise ValueError("--benchmark-pages-dir is required for --benchmark mmlongbench.")
            examples = (
                load_mmlongbench_from_json(args.benchmark_file)
                if args.benchmark_file is not None
                else load_mmlongbench_from_hf()
            )
            bstats = record_benchmark_subset(
                examples=examples,
                pages_dir=args.benchmark_pages_dir,
                readers=readers,
                answerer=answerer,
                cache_path=args.benchmark_output,
                limit_docs=args.benchmark_limit,
                seed=args.seed,
                overwrite=args.overwrite,
            )
            errors += bstats["pages"]["errors"] + bstats["answers"]["errors"]
            print(f"Benchmark done: {bstats}. Cache saved to {args.benchmark_output}")
            return 0 if errors == 0 else 1

        corpus = ensure_corpus_ready(args.corpus, seed=args.seed)
        p_stats = record_pages(readers, corpus["pages"], args.corpus, args.output, args.overwrite, args.limit)
        errors += p_stats["errors"]
        print(f"Pages done: {p_stats}. Cache saved to {args.output}")
        if args.record_answers:
            _, questions = load_corpus_and_questions(args.corpus)
            a_stats = record_answers(
                answerer=answerer,
                corpus=corpus,
                questions=questions,
                corpus_dir=args.corpus,
                cache_path=args.output,
                reader_names=[r.name for r in readers],
                chunkers=args.answer_chunkers,
                overwrite=args.overwrite,
                limit=args.limit,
            )
            errors += a_stats["errors"]
            print(f"Answers done: {a_stats}. Cache saved to {args.output}")
    except ModelLoadError as exc:
        print(f"[FATAL] Model loading failed: {exc}")
        return 1
    finally:
        PatramReader.release_shared_models()
        gc.collect()
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

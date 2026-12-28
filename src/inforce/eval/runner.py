"""Evaluation matrix runner (reader x chunker x status filter x quality gate)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from inforce.answer.base import Answerer, extract_as_of_date
from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.answer.patram import CachedPatramAnswerer
from inforce.eval.demo_export import export_demo_bundle
from inforce.eval.metrics import EvalRow, compute_eval_row
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain, build_chain_from_pages
from inforce.models import AnswerResult, PageText, Question, RetrievalHit
from inforce.quality import PageQuality, QualityGateConfig, assess_page_quality, measure_image_quality
from inforce.readers.cached import CachedReader, CacheStore
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.retriever import CircularRetriever

__all__ = [
    "export_demo_bundle",
    "format_markdown_table",
    "load_corpus_and_questions",
    "run_eval_matrix",
    "run_single_config",
]


def load_corpus_and_questions(corpus_dir: str | Path) -> tuple[dict[str, Any], list[Question]]:
    """Load corpus.json and questions.json from a corpus directory."""
    root = Path(corpus_dir)
    corpus = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
    raw_qs = json.loads((root / "questions.json").read_text(encoding="utf-8"))
    return corpus, [Question.from_dict(q) for q in raw_qs]


def _group_pages_by_opaque_doc(corpus: dict[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    """Group corpus pages by opaque document IDs (no circular_no metadata leak)."""
    pages_by_id = {p["page_id"]: p for p in corpus["pages"]}
    grouped: list[tuple[str, list[dict[str, Any]]]] = []
    assigned: set[str] = set()
    for idx, circ in enumerate(corpus.get("circulars", [])):
        doc_pages = [pages_by_id[pid] for pid in circ.get("page_ids", []) if pid in pages_by_id]
        if doc_pages:
            doc_pages.sort(key=lambda item: int(item.get("page_num", 1)))
            grouped.append((f"doc_{idx:04d}", doc_pages))
            assigned.update(p["page_id"] for p in doc_pages)

    next_idx, current = len(grouped), []
    for page in corpus["pages"]:
        if page["page_id"] in assigned:
            continue
        if int(page.get("page_num", 1)) == 1 and current:
            grouped.append((f"doc_{next_idx:04d}", current))
            next_idx += 1
            current = []
        current.append(page)
    if current:
        grouped.append((f"doc_{next_idx:04d}", current))
    return grouped


def _read_pages_from_cache(
    corpus: dict[str, Any],
    corpus_dir: Path,
    reader: CachedReader,
) -> tuple[SupersessionChain, dict[str, list[PageInput]], list[PageInput]]:
    """Replay cached pages and build the supersession chain from OCR text only."""
    pages_by_doc: dict[str, list[PageText]] = {}
    page_meta_by_id: dict[str, dict[str, Any]] = {}
    for doc_id, doc_pages in _group_pages_by_opaque_doc(corpus):
        pt_list: list[PageText] = []
        for p in doc_pages:
            page_id = p["page_id"]
            pt_list.append(reader.read(corpus_dir / p["image_path"], page_id=page_id))
            page_meta_by_id[page_id] = p
        pages_by_doc[doc_id] = pt_list

    chain, doc_to_cno = build_chain_from_pages(pages_by_doc)
    pages_by_cno: dict[str, list[PageInput]] = defaultdict(list)
    all_pages: list[PageInput] = []
    for doc_id, pt_list in pages_by_doc.items():
        cno = doc_to_cno[doc_id]
        title = chain.circulars[cno].title if cno in chain.circulars else ""
        for pt in pt_list:
            meta = page_meta_by_id[pt.page_id]
            inp = PageInput(
                circular_no=cno,
                page_id=pt.page_id,
                page_num=int(meta["page_num"]),
                text=pt.text,
                image_path=str(corpus_dir / meta["image_path"]),
                title=title,
            )
            pages_by_cno[cno].append(inp)
            all_pages.append(inp)
    return chain, pages_by_cno, all_pages


def _compute_image_stats_map(corpus: dict[str, Any], corpus_dir: Path) -> dict[str, tuple[int, int, float]]:
    stats: dict[str, tuple[int, int, float]] = {}
    for p in corpus.get("pages", []):
        img_path = corpus_dir / p["image_path"]
        if img_path.exists() and img_path.is_file():
            stats[p["page_id"]] = measure_image_quality(img_path)
    return stats


def _assess_corpus_quality(
    all_pages: list[PageInput],
    cache_store: CacheStore,
    reader_name: str,
    image_stats: dict[str, tuple[int, int, float]],
    quality_config: QualityGateConfig | None = None,
) -> dict[str, PageQuality]:
    peer_readers = [r for r in cache_store.reader_names() if r != reader_name]
    out: dict[str, PageQuality] = {}
    for page in all_pages:
        secondary_text = next(
            (pt.text for peer in peer_readers if (pt := cache_store.get(peer, page.page_id)) is not None),
            None,
        )
        out[page.page_id] = assess_page_quality(
            page_id=page.page_id,
            text=page.text,
            image_path=page.image_path,
            secondary_text=secondary_text,
            config=quality_config,
            cached_image_stats=image_stats.get(page.page_id),
        )
    return out


def _replay_patram_answers(
    answer_store: CacheStore | None,
    config_tag: str,
    records: list[tuple[Question, list[RetrievalHit], AnswerResult]],
    chain: SupersessionChain,
    pages_by_cno: dict[str, list[PageInput]],
    page_quality: dict[str, PageQuality] | None,
) -> list[tuple[Question, AnswerResult]]:
    if answer_store is None or "patram_vlm" not in answer_store.answers:
        return []
    cached_patram = CachedPatramAnswerer(answer_store, config_tag=config_tag)
    out: list[tuple[Question, AnswerResult]] = []
    for q, hits, _ in records:
        try:
            res = cached_patram.answer(
                question=q.question,
                hits=hits,
                chain=chain,
                as_of=extract_as_of_date(q.question),
                pages_by_circular=pages_by_cno,
                page_quality=page_quality,
            )
            out.append((q, res))
        except KeyError:
            continue
    return out


def run_single_config(
    corpus: dict[str, Any],
    corpus_dir: Path,
    questions: list[Question],
    cache_store: CacheStore,
    reader_name: str,
    chunker_name: str,
    status_filter: bool,
    top_k: int = 5,
    answerer: Answerer | None = None,
    quality_gate: bool = False,
    quality_config: QualityGateConfig | None = None,
    image_stats: dict[str, tuple[int, int, float]] | None = None,
    answer_store: CacheStore | None = None,
    translate_hindi: bool = True,
) -> tuple[EvalRow, list[tuple[Question, list[RetrievalHit], AnswerResult]], SupersessionChain]:
    """Run one (reader, chunker, status_filter, quality_gate) evaluation cell."""
    reader = CachedReader(cache_store, reader_name=reader_name)
    chain, pages_by_cno, all_pages = _read_pages_from_cache(corpus, corpus_dir, reader)
    chunks = get_chunker(chunker_name).chunk(all_pages)
    retriever = CircularRetriever(chunks=chunks, chain=chain)
    ans_engine = answerer or ExtractiveBaselineAnswerer()

    page_quality: dict[str, PageQuality] | None = None
    if quality_gate:
        stats_map = image_stats if image_stats is not None else _compute_image_stats_map(corpus, corpus_dir)
        page_quality = _assess_corpus_quality(all_pages, cache_store, reader_name, stats_map, quality_config)

    records: list[tuple[Question, list[RetrievalHit], AnswerResult]] = []
    for q in questions:
        as_of: date | None = extract_as_of_date(q.question)
        asked = to_english_query(q.question)[0] if translate_hindi else q.question
        hits = retriever.search(query=asked, top_k=top_k, as_of=as_of, filter_superseded=status_filter)
        res = ans_engine.answer(
            question=asked,
            hits=hits,
            chain=chain,
            as_of=as_of,
            pages_by_circular=pages_by_cno,
            page_quality=page_quality,
        )
        records.append((q, hits, res))

    tag = f"{reader_name}|{chunker_name}|{'on' if status_filter else 'off'}"
    patram_recs = _replay_patram_answers(
        answer_store or cache_store, tag, records, chain, pages_by_cno, page_quality
    )
    row = compute_eval_row(
        reader=reader_name,
        chunker=chunker_name,
        status_filter=status_filter,
        top_k=top_k,
        records=records,
        quality_gate=quality_gate,
        patram_records=patram_recs or None,
    )
    return row, records, chain


def run_eval_matrix(
    corpus_dir: str | Path,
    cache_path: str | Path,
    chunkers: tuple[str, ...] = ("page", "paragraph", "table"),
    readers: list[str] | None = None,
    top_k: int = 5,
    quality_gates: tuple[bool, ...] = (False, True),
    quality_config: QualityGateConfig | None = None,
    answer_cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full reader x chunker x filter x quality-gate matrix from cache."""
    c_dir = Path(corpus_dir)
    corpus, questions = load_corpus_and_questions(c_dir)
    store = CacheStore.load(cache_path)
    ans_store = CacheStore.load(answer_cache_path) if answer_cache_path else store
    reader_list = readers or store.reader_names()
    image_stats = _compute_image_stats_map(corpus, c_dir) if any(quality_gates) else {}

    rows: list[EvalRow] = []
    best_on = best_off = best_chain = None
    if "patram_markdown" in reader_list:
        showcase_reader = "patram_markdown"
    else:
        non_json = [r for r in reader_list if r != "patram_json"]
        showcase_reader = non_json[0] if non_json else (reader_list[0] if reader_list else "")
    showcase_chunker = "page" if "page" in chunkers else chunkers[0]

    for r_name in reader_list:
        for c_name in chunkers:
            for filt in (False, True):
                for gate in quality_gates:
                    row, recs, chain = run_single_config(
                        corpus, c_dir, questions, store, r_name, c_name, filt,
                        top_k=top_k, quality_gate=gate, quality_config=quality_config,
                        image_stats=image_stats, answer_store=ans_store,
                    )
                    rows.append(row)
                    if r_name == showcase_reader and c_name == showcase_chunker and not gate:
                        best_chain = chain
                        if filt:
                            best_on = recs
                        else:
                            best_off = recs

    return {
        "meta": {
            "simulated_cache": bool(store.meta.get("simulated", False)),
            "cache_warning": store.meta.get("warning", ""),
            "corpus_meta": corpus.get("meta", {}),
            "top_k": top_k,
            "has_patram_answers": "patram_vlm" in ans_store.answers,
        },
        "rows": rows,
        "showcase": {
            "reader": showcase_reader,
            "chunker": showcase_chunker,
            "filter_on": best_on,
            "filter_off": best_off,
            "chain": best_chain,
            "corpus_pages": {p["page_id"]: p for p in corpus.get("pages", [])},
            "corpus_seed": int(corpus.get("meta", {}).get("seed", 42)),
            "cache_store": store,
        },
    }


def format_markdown_table(rows: list[EvalRow]) -> str:
    """Format evaluation rows with Extractive CPU Baseline vs Patram Answerer columns."""
    header = (
        "| Reader | Chunker | Filter | Gate | Extractive Baseline Acc (95% CI) | "
        "Patram Answerer Acc (95% CI) | Wrong Rate (95% CI) | Review Rate (95% CI) | "
        "Stale Rate (95% CI) | Citation Acc (95% CI) | Recall@k (95% CI) | Not-Found Acc (95% CI) |"
    )
    sep = "| --- | --- | :---: | :---: | --- | --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, sep]
    for r in rows:
        patram_cell = r.patram_answer_acc.fmt() if r.patram_answer_acc is not None else "not recorded"
        lines.append(
            f"| {r.reader} | {r.chunker} | {'ON' if r.status_filter else 'OFF'} | "
            f"{'ON' if r.quality_gate else 'OFF'} | {r.answer_acc.fmt()} | {patram_cell} | "
            f"{r.answered_wrong_rate.fmt()} | {r.sent_to_review_rate.fmt()} | "
            f"{r.stale_rate.fmt()} | {r.citation_acc.fmt()} | "
            f"{r.recall_at_k.fmt()} | {r.not_found_acc.fmt()} |"
        )
    return "\n".join(lines)

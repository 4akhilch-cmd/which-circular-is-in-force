"""Helpers for the 'Try Your Own Documents' workflow (Kaggle T4x2 + CPU testable)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from inforce.answer.base import Answerer
from inforce.answer.patram import PatramAnswerer
from inforce.answer.stepped import SteppedPatramAnswerer
from inforce.links.chain import build_chain_from_pages
from inforce.models import PageText
from inforce.pipeline import (
    DEFAULT_INDEX_PATH,
    _serialize_chain,
    ask_index,
    discover_documents,
    load_index,
)
from inforce.readers.base import Reader
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader

DEFAULT_MAX_PAGES = 30
DEFAULT_SECONDS_PER_PAGE = 18.0


def estimate_read_time(
    num_pages: int,
    seconds_per_page: float = DEFAULT_SECONDS_PER_PAGE,
) -> dict[str, Any]:
    """Return a rough wall-clock estimate for reading `num_pages` with Patram on Kaggle T4x2."""
    pages = max(0, int(num_pages))
    est_sec = round(pages * float(seconds_per_page), 1)
    est_min = round(est_sec / 60.0, 1)
    summary = (
        f"Estimated Patram 1.5 read time on Kaggle T4x2: ~{est_min:.1f} min "
        f"({int(round(est_sec))}s) for {pages} page(s) at ~{seconds_per_page:.0f}s/page."
    )
    return {
        "num_pages": pages,
        "seconds_per_page": float(seconds_per_page),
        "estimated_seconds": est_sec,
        "estimated_minutes": est_min,
        "summary": summary,
    }


def fair_page_counts(sizes: list[int], max_pages: int) -> list[int]:
    """Share the page limit between documents, so a long one cannot crowd out the rest."""
    counts = [0] * len(sizes)
    left = min(max_pages, sum(sizes))
    while left:
        for i, size in enumerate(sizes):
            if left and counts[i] < size:
                counts[i] += 1
                left -= 1
    return counts


def build_kaggle_patram_pair(
    model_id: str = DEFAULT_PATRAM_MODEL,
    max_read_tokens: int = 2048,
    max_answer_tokens: int = 256,
) -> tuple[PatramReader, SteppedPatramAnswerer]:
    """Build a reader and an answer writer sharing ONE float16 device_map='auto' model copy."""
    reader = PatramReader(
        mode="markdown",
        model_id=model_id,
        max_new_tokens=max_read_tokens,
        device_map="auto",
        torch_dtype="float16",
        share_model=True,
    )
    writer = PatramAnswerer(
        model_id=model_id,
        max_new_tokens=max_answer_tokens,
        device_map="auto",
        torch_dtype="float16",
        share_model=True,
    )
    return reader, SteppedPatramAnswerer(model=writer)


def prepare_folder(
    folder: str | Path,
    reader: Reader,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    max_pages: int = DEFAULT_MAX_PAGES,
    seconds_per_page: float = DEFAULT_SECONDS_PER_PAGE,
) -> dict[str, Any]:
    """Discover PDFs/images, cap to `max_pages`, print time estimate, read, and save index."""
    if max_pages < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages}")

    idx_file = Path(index_path)
    rendered_dir = idx_file.parent / f"{idx_file.stem}_pages"
    docs = discover_documents(folder, rendered_dir=rendered_dir)

    total_discovered = sum(len(specs) for _, specs in docs)
    capped = total_discovered > max_pages

    capped_docs: list[tuple[str, list[dict[str, Any]]]] = []
    share = fair_page_counts([len(specs) for _, specs in docs], max_pages)
    for (doc_id, specs), count in zip(docs, share):
        if count:
            capped_docs.append((doc_id, specs[:count]))
        if count < len(specs):
            print(f"[CAP] {doc_id}: reading {count} of {len(specs)} page(s).")

    processed_pages = sum(len(specs) for _, specs in capped_docs)
    time_est = estimate_read_time(processed_pages, seconds_per_page=seconds_per_page)
    if capped:
        print(
            f"[CAP] Found {total_discovered} pages; reading {processed_pages} of them "
            f"(max_pages={max_pages})."
        )
    print(time_est["summary"])

    pages_by_doc: dict[str, list[PageText]] = {}
    spec_by_pid: dict[str, dict[str, Any]] = {}
    for doc_id, page_specs in capped_docs:
        pt_list: list[PageText] = []
        for spec in page_specs:
            kwargs: dict[str, Any] = {"page_id": spec["page_id"]}
            if "pdf_path" in spec:
                kwargs["pdf_path"] = spec["pdf_path"]
                kwargs["page_index"] = spec["page_index"]
            source = spec["image_path"] or spec.get("pdf_path", "")
            pt = reader.read(source, **kwargs)
            pt_list.append(pt)
            spec_by_pid[spec["page_id"]] = spec
        pages_by_doc[doc_id] = pt_list

    chain, doc_to_cno = build_chain_from_pages(pages_by_doc)
    page_records: list[dict[str, Any]] = []
    for doc_id, pt_list in pages_by_doc.items():
        cno = doc_to_cno[doc_id]
        title = chain.circulars[cno].title if cno in chain.circulars else ""
        for pt in pt_list:
            spec = spec_by_pid[pt.page_id]
            page_records.append(
                {
                    "doc_id": doc_id,
                    "circular_no": cno,
                    "page_id": pt.page_id,
                    "page_num": spec["page_num"],
                    "text": pt.text,
                    "image_path": spec["image_path"],
                    "source_file": spec["source_file"],
                    "title": title,
                }
            )

    num_links = sum(len(m.links) for m in chain.circulars.values())
    has_links = num_links > 0
    retrieval_mode = "inforce" if has_links else "plain_retrieval"
    mode_note = (
        f"Detected {num_links} supersession/amendment link(s); in-force date filtering is active."
        if has_links
        else "No supersession or amendment language detected in these documents; falling back to plain retrieval."
    )

    payload = {
        "meta": {
            "source_folder": str(Path(folder).resolve()),
            "reader": reader.name,
            "num_documents": len(capped_docs),
            "num_pages": len(page_records),
            "total_discovered_pages": total_discovered,
            "capped": capped,
            "max_pages": max_pages,
            "has_supersession_links": has_links,
            "retrieval_mode": retrieval_mode,
        },
        "pages": page_records,
        "chain": _serialize_chain(chain),
    }
    idx_file.parent.mkdir(parents=True, exist_ok=True)
    idx_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "index_path": str(idx_file),
        "num_documents": len(capped_docs),
        "total_discovered_pages": total_discovered,
        "num_pages": len(page_records),
        "capped": capped,
        "max_pages": max_pages,
        "time_estimate": time_est,
        "num_links": num_links,
        "has_supersession_links": has_links,
        "retrieval_mode": retrieval_mode,
        "mode_note": mode_note,
    }


def ask_folder(
    question: str,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    answerer: Answerer | None = None,
    as_of: date | None = None,
    chunker_name: str = "page",
    top_k: int = 5,
) -> dict[str, Any]:
    """Answer a question over a prepared index, using plain retrieval if no supersession links exist."""
    chain, _, _, _ = load_index(index_path)
    has_links = any(bool(m.links) for m in chain.circulars.values())
    result = ask_index(
        question=question,
        index_path=index_path,
        answerer=answerer,
        as_of=as_of,
        chunker_name=chunker_name,
        top_k=top_k,
        filter_superseded=has_links,
    )
    result["has_supersession_links"] = has_links
    result["retrieval_mode"] = "inforce" if has_links else "plain_retrieval"
    result["mode_note"] = (
        "Supersession links detected — filtered to documents in force."
        if has_links
        else "No supersession language detected in these documents — answered using plain retrieval."
    )
    return result

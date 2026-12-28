"""Live question-answering entry point backed by recorded Patram 1.5 readings."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from inforce.answer.base import extract_as_of_date
from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.eval.demo_export import clean_page_read
from inforce.eval.runner import _read_pages_from_cache
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain
from inforce.models import AnswerResult
from inforce.readers.cached import CachedReader, CacheStore
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.retriever import CircularRetriever

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*|\s*```")
_REPLACED_WITHOUT_VALUE_RE = re.compile(r"\s*\(replaced [^)\d]*\)$")


def _clean_inline(text: str) -> str:
    cleaned = _FENCE_RE.sub("", text or "").strip()
    return re.sub(r"\s+", " ", cleaned)


def _answer_without_note(res: AnswerResult) -> str:
    """Return the answer alone; the uncertainty note is sent as its own flag."""
    text = _clean_inline(res.answer)
    note = _clean_inline(res.uncertainty_note)
    text = text.replace(f" ({note})", "") if note else text
    return _REPLACED_WITHOUT_VALUE_RE.sub("", text)


def _display_status(raw_status: str | None) -> str:
    if raw_status in {"current", "amended"}:
        return "in force"
    if raw_status in {"superseded", "repealed"}:
        return "replaced"
    if raw_status == "not_yet_effective":
        return "not yet effective"
    return ""


@dataclass(frozen=True)
class _LiveRuntime:
    store: CacheStore
    chain: SupersessionChain
    pages_by_cno: dict[str, list[PageInput]]
    retriever: CircularRetriever
    answerer: ExtractiveBaselineAnswerer


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=4)
def _load_runtime(repo_root_str: str) -> _LiveRuntime:
    root = Path(repo_root_str)
    corpus_dir = root / "synth_corpus"
    corpus_path = corpus_dir / "corpus.json"
    cache_path = root / "cache" / "recorded_cache.json"

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    store = CacheStore.load(cache_path)
    reader = CachedReader(store, reader_name="patram_markdown")

    chain, pages_by_cno, all_pages = _read_pages_from_cache(corpus, corpus_dir, reader)
    chunks = get_chunker("page").chunk(all_pages)
    retriever = CircularRetriever(chunks=chunks, chain=chain)
    answerer = ExtractiveBaselineAnswerer()
    return _LiveRuntime(
        store=store,
        chain=chain,
        pages_by_cno=pages_by_cno,
        retriever=retriever,
        answerer=answerer,
    )


def _validate_inputs(question: str, as_of: str | None) -> tuple[str, str, str, date | None]:
    if not isinstance(question, str):
        raise ValueError("Question must be text.")
    clean_q = question.strip()
    if len(clean_q) < 3 or len(clean_q) > 300:
        raise ValueError("Please enter a question between 3 and 300 characters.")

    parsed_date: date | None = None
    if as_of is not None:
        if not isinstance(as_of, str):
            raise ValueError("Date must be in YYYY-MM-DD format or empty.")
        clean_as_of = as_of.strip()
        if clean_as_of:
            if not _ISO_DATE_RE.match(clean_as_of):
                raise ValueError("Date must be in YYYY-MM-DD format or empty.")
            try:
                parsed_date = date.fromisoformat(clean_as_of)
            except ValueError as exc:
                raise ValueError("Please enter a valid calendar date in YYYY-MM-DD format.") from exc

    english_q, language = to_english_query(clean_q)
    if parsed_date is None:
        parsed_date = extract_as_of_date(english_q)

    return clean_q, english_q, language, parsed_date


def _format_answer_block(
    res: AnswerResult,
    chain: SupersessionChain,
    as_of_date: date | None,
    *,
    include_replaced: bool = False,
) -> dict[str, Any]:
    primary_cit = res.citations[0] if res.citations else None
    doc = primary_cit.circular_no if primary_cit else (res.source_circular or None)
    page = int(primary_cit.page_num) if primary_cit else None
    status = _display_status(chain.status(doc, as_of=as_of_date)) if doc else ""

    block: dict[str, Any] = {
        "answer": _answer_without_note(res),
        "uncertain": bool(res.chain_uncertain),
        "not_found": bool(res.is_not_found),
        "document": doc,
        "page": page,
        "evidence": _clean_inline(res.evidence),
        "status": status,
    }
    if include_replaced:
        block["replaced_value"] = _clean_inline(res.replaced_value) if res.replaced_value else None
    return block


def ask_live(
    question: str,
    as_of: str | None = None,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Answer a question with plain search and in-force search using saved Patram 1.5 readings."""
    clean_q, english_q, language, as_of_date = _validate_inputs(question, as_of)
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    rt = _load_runtime(str(root))

    hits_plain = rt.retriever.search(
        query=english_q,
        top_k=5,
        as_of=as_of_date,
        filter_superseded=False,
    )
    res_plain = rt.answerer.answer(
        question=english_q,
        hits=hits_plain,
        chain=rt.chain,
        as_of=as_of_date,
        pages_by_circular=rt.pages_by_cno,
        page_quality=None,
    )

    hits_inforce = rt.retriever.search(
        query=english_q,
        top_k=5,
        as_of=as_of_date,
        filter_superseded=True,
    )
    res_inforce = rt.answerer.answer(
        question=english_q,
        hits=hits_inforce,
        chain=rt.chain,
        as_of=as_of_date,
        pages_by_circular=rt.pages_by_cno,
        page_quality=None,
    )

    primary_cit = (
        res_inforce.citations[0]
        if res_inforce.citations
        else (res_plain.citations[0] if res_plain.citations else None)
    )
    page_id = primary_cit.page_id if primary_cit else ""
    page_image = f"assets/{page_id}.png" if page_id else ""

    patram_pt = rt.store.get("patram_markdown", page_id) if page_id else None
    tess_pt = rt.store.get("tesseract", page_id) if page_id else None

    anchor_cno = res_inforce.source_circular or res_plain.source_circular
    chain_items: list[dict[str, str]] = []
    if anchor_cno and anchor_cno in rt.chain.circulars:
        for cno in rt.chain.chain_for(anchor_cno):
            meta = rt.chain.circulars[cno]
            chain_items.append(
                {
                    "document": cno,
                    "effective_date": meta.issue_date.isoformat() if meta.issue_date else "",
                    "status": _display_status(rt.chain.status(cno, as_of=as_of_date)),
                }
            )

    return {
        "question": clean_q,
        "understood_as": english_q,
        "language": language,
        "as_of": as_of_date.isoformat() if as_of_date else None,
        "plain": _format_answer_block(res_plain, rt.chain, as_of_date, include_replaced=False),
        "inforce": _format_answer_block(res_inforce, rt.chain, as_of_date, include_replaced=True),
        "chain": chain_items,
        "page_image": page_image,
        "patram_text": clean_page_read(patram_pt.text) if patram_pt else "",
        "tesseract_text": clean_page_read(tess_pt.text) if tess_pt else "",
    }

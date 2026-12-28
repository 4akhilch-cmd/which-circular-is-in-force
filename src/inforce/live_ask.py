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

_WORD_RE = re.compile(r"[a-z]{3,}")
# Words that shape a question but say nothing about its subject.
_QUESTION_WORDS = frozenset(
    """
    about accounts according all allowed amount and any apply applicable are ask authority before
    borrower can cap change changed changes circular circulars could current currently date
    day did does each for force from full get give given had has have how into its latest let limit loan loans
    many max maximum may mean min minimum much must need new newest now old older one per please present previous
    ratio regulator replaced required requirement rule rules say send set should show some tell than that the
    their them then there these they this today under until used using value was were what when where which who
    will with would you your rupees inr rate percent percentage number
    keep hold holds held send store money amounts people person someone customer customers bank banks user users
    allow permitted possible right upto more less than only time times long often happens happen know want
    new latest updated update revised revision standard fixed level ceiling cap mandatory compulsory
    """.split()
)


def missing_subject_words(question: str, page_text: str) -> list[str]:
    """List the question's subject words that the cited page never mentions."""
    stems = {word[:5] for word in _WORD_RE.findall(page_text.lower())}
    words = dict.fromkeys(_WORD_RE.findall(question.lower()))
    return [word for word in words if word not in _QUESTION_WORDS and word[:5] not in stems]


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


def _refuse_if_off_topic(
    res: AnswerResult, question: str, store: CacheStore, language: str
) -> tuple[AnswerResult, list[str]]:
    """Turn an answer into "not found" when its page never mentions what was asked about.

    The word check runs on English questions only: translated Hindi leaves too many stray words.
    """
    if res.is_not_found or not res.citations:
        return res, []
    page = store.get("patram_markdown", res.citations[0].page_id)
    page_text = f"{res.evidence} {page.text if page else ''}"
    missing = missing_subject_words(question, page_text) if language == "en" else []
    if not missing and any(ch.isdigit() for ch in res.answer):
        return res, []
    return AnswerResult(answer="not found", is_not_found=True), missing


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

    res_plain, _ = _refuse_if_off_topic(res_plain, english_q, rt.store, language)
    res_inforce, missing_words = _refuse_if_off_topic(res_inforce, english_q, rt.store, language)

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
        "missing_words": missing_words,
        "chain": chain_items,
        "page_image": page_image,
        "patram_text": clean_page_read(patram_pt.text) if patram_pt else "",
        "tesseract_text": clean_page_read(tess_pt.text) if tess_pt else "",
    }

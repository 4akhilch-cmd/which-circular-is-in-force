"""Live question-answering entry point backed by recorded Patram 1.5 readings."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from inforce.answer.base import extract_as_of_date
from inforce.answer.stepped import fix_rupee_misread
from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.eval.demo_export import clean_page_read
from inforce.eval.runner import _read_pages_from_cache
from inforce.everyday import as_rule_question, closest_names, period_end, rule_names, subject_text
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain
from inforce.live_patram import RecordedPatram
from inforce.models import AnswerResult
from inforce.readers.cached import CachedReader, CacheStore
from inforce.retrieve.chunkers import PageInput, get_chunker
from inforce.retrieve.retriever import CircularRetriever

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*|\s*```")
_ONE_VALUE_RE = re.compile(r"\b\d[\d.]*(?: (?:hours?|days?|months?)\b|%)")
_REPLACED_WITHOUT_VALUE_RE = re.compile(r"\s*\(replaced [^)\d]*\)$")

_HINDI_SUBJECTS = {
    "ब्याज": "interest", "byaj": "interest", "interest": "interest", "नाबालिग": "minors", "nabalig": "minors",
    "minor": "minors", "वरिष्ठ": "senior", "senior": "senior", "छात्र": "student", "student": "student",
    "पेंशन": "pension", "pension": "pension", "किसान": "farmers", "kisan": "farmers", "महिला": "women", "mahila": "women",
    "जीएसटी": "gst", "gst": "gst", "गृह": "home", "home": "home", "सोने": "gold", "sona": "gold", "gold": "gold",
    "क्रिप्टो": "crypto", "crypto": "crypto", "पासपोर्ट": "passport", "passport": "passport", "यूपीआई": "upi", "upi": "upi",
    "दैनिक": "daily", "रोज़": "daily", "roz": "daily", "प्रतिदिन": "daily",
}
_WORD_RE = re.compile(r"[a-z]{3,}")
# Words that shape a question but say nothing about its subject.
_QUESTION_WORDS = frozenset(
    """
    about accounts according all allowed amount and any apply applicable are ask authority before
    borrower can cap change changed changes circular circulars could current currently date
    did does each for force from full get give given had has have how into its latest let limit
    many max maximum may mean min minimum much must need new newest now old older one per please present previous
    ratio regulator replaced required requirement rule rules say send set should show some tell than that the
    their them then there these they this today under until used using value was were what when where which who
    will with would you your rupees inr rate percent percentage number
    mfca keep hold holds held send store money amounts people person someone customer customers bank banks user users
    allow permitted possible right upto more less than only tell find pay times long often happens happen know want
    new latest updated update revised revision standard fixed level ceiling cap mandatory compulsory
    """.split()
)


def _stems(text: str) -> set[str]:
    return {word[:5] for word in _WORD_RE.findall(subject_text(text))}


def _common_stems(texts: list[str]) -> frozenset[str]:
    """Words printed on a third of the pages or more."""
    counts = Counter(stem for text in texts for stem in _stems(text))
    return frozenset(stem for stem, count in counts.items() if count >= len(texts) / 3)


def _own_lines(text: str, common: frozenset[str]) -> str:
    """Drop headings and paragraphs that repeat on most pages: they say nothing about this one."""
    kept = []
    for line in text.splitlines():
        stems = _stems(line)
        allowed = 0.7 if len(stems) >= 12 else 1.0
        if rule_names([line]) or len(stems & common) < allowed * len(stems):
            kept.append(line)
    return "\n".join(kept)


def missing_subject_words(question: str, page_text: str, common: frozenset[str] = frozenset()) -> list[str]:
    """List the question's subject words that the cited page never mentions, standard wording aside."""
    stems = _stems(_own_lines(page_text, common))
    if "lendi" in stems:
        stems |= {"loan", "loans"}
    if "filin" in stems:
        stems.add("retur")
    words = dict.fromkeys(_WORD_RE.findall(subject_text(question)))
    return [word for word in words if word not in _QUESTION_WORDS and word[:5] not in stems]


def _clean_inline(text: str) -> str:
    cleaned = _FENCE_RE.sub("", text or "").strip()
    return re.sub(r"\s+", " ", cleaned)


def _answer_without_note(res: AnswerResult) -> str:
    """Return the answer alone; the uncertainty note is sent as its own flag."""
    text = fix_rupee_misread(_clean_inline(res.answer))
    note = _clean_inline(res.uncertainty_note)
    text = text.replace(f" ({note})", "") if note else text
    text = _REPLACED_WITHOUT_VALUE_RE.sub("", text)
    values = _ONE_VALUE_RE.findall(text) if len(text) > 60 else []
    return values[0] if len(values) == 1 else text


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
    names: list[str]
    common: frozenset[str]
    patram: RecordedPatram


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _evidence(
    question: str, retriever: CircularRetriever, answerer: ExtractiveBaselineAnswerer, chain: SupersessionChain, pages: dict[str, list[PageInput]]
) -> str:
    """The line the simple rule quotes for a recorded question, which names the rule it is about."""
    asked, as_of = to_english_query(question)[0], extract_as_of_date(question)
    hits = retriever.search(query=asked, top_k=5, as_of=as_of, filter_superseded=True)
    return answerer.answer(question=asked, hits=hits, chain=chain, as_of=as_of, pages_by_circular=pages).evidence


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
    patram = RecordedPatram(store, chain, pages_by_cno, retriever)
    questions = json.loads((corpus_dir / "questions.json").read_text(encoding="utf-8"))
    patram.learn((q["question"], _evidence(q["question"], retriever, answerer, chain, pages_by_cno)) for q in questions)
    return _LiveRuntime(
        store=store,
        chain=chain,
        pages_by_cno=pages_by_cno,
        retriever=retriever,
        answerer=answerer,
        names=rule_names(page.text for page in all_pages),
        patram=patram,
        common=_common_stems([page.text for page in all_pages]),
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
        parsed_date = extract_as_of_date(english_q) or period_end(english_q)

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
    res: AnswerResult, question: str, rt: _LiveRuntime, language: str, original: str
) -> tuple[AnswerResult, list[str]]:
    """Turn an answer into "not found" when its page never mentions what was asked about.

    Translated Hindi leaves too many stray words for the full check, so it looks for a few common subjects.
    """
    if res.is_not_found or not res.citations:
        return res, []
    page = rt.store.get("patram_markdown", res.citations[0].page_id)
    page_text = f"{res.evidence} {page.text if page else ''}"
    if language != "en":
        question = " ".join(
            english
            for word, english in _HINDI_SUBJECTS.items()
            if re.search(rf"\b{word}s?\b" if word.isascii() else word, original.lower())
        )
    missing = missing_subject_words(question, page_text, rt.common)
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
    asked = as_rule_question(english_q, rt.names) if language == "en" else None
    english_q = asked or english_q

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

    res_plain, _ = _refuse_if_off_topic(res_plain, english_q, rt, language, clean_q)
    res_inforce, missing_words = _refuse_if_off_topic(res_inforce, english_q, rt, language, clean_q)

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
        "reworded": asked is not None,
        "as_of": as_of_date.isoformat() if as_of_date else None,
        "plain": _format_answer_block(res_plain, rt.chain, as_of_date, include_replaced=False),
        "inforce": _format_answer_block(res_inforce, rt.chain, as_of_date, include_replaced=True),
        "missing_words": missing_words,
        "patram": rt.patram.answer(clean_q, res_inforce, as_of_date),
        "nearby": closest_names(english_q, rt.names) if res_inforce.is_not_found else [],
        "chain": chain_items,
        "page_image": page_image,
        "patram_text": clean_page_read(patram_pt.text) if patram_pt else "",
        "tesseract_text": clean_page_read(tess_pt.text) if tess_pt else "",
    }

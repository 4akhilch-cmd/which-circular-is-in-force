"""Patram answers in small steps: one page and one simple question at a time.

Patram reads a single page well but says "not found" when a question mentions another date or
an earlier version. So the date is dropped (the in-force filter has already used it), a question
about a change becomes two questions on two pages, and a miss moves on to the next page found.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from datetime import date

from inforce.answer.base import Answerer, format_uncertainty_note, strip_as_of_clause
from inforce.answer.candidates import best_line_and_value
from inforce.answer.patram import PatramAnswerer
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain
from inforce.models import AnswerResult, Chunk, Citation, RetrievalHit
from inforce.quality import PageQuality
from inforce.readers.cached import CacheStore
from inforce.retrieve.chunkers import PageInput

STEP_STORE = "patram_steps"
MAX_PAGES = 3

_CHANGE_RE = re.compile(
    r"\b(chang\w*|revis\w*|replac\w*|previous\w*|compared|prior\s+(?:version|circular|rule)|"
    r"(?:earlier|old|former)\s+(?:\w+\s+)?(?:amount|circular|figure|limit|rate|rule|target|value|version)|"
    r"(?:move|rise|increase|tighten|drop|fall)\w*\s+to\b.*\bfrom)\b",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\s*\[[^\]]*\bp\.\s*\d+\]\.?")
_MISSING_RE = re.compile(
    r"^\W*(?:not\s+found|not\s+answerable|unanswerable)\b|"
    r"\b(?:does|do)\s+not\s+(?:contain|provide|include|specify|mention|state)\b|\bno\s+information\b",
    re.IGNORECASE,
)
_RUPEE_MISREAD_RE = re.compile(r"(?<!\w)(?:[A-Z]IR|₹\s?R)(?=\s?\d)")

AskPage = Callable[[str, Chunk], str]


def is_change_question(question: str) -> bool:
    """Whether the question compares a rule with its earlier version."""
    return bool(_CHANGE_RE.search(to_english_query(question)[0]))


def build_step_prompt(question: str, chunk: Chunk, compare: bool) -> str:
    """Ask for one value from one page."""
    lines = ["Answer the question using ONLY the page image and extracted evidence below."]
    if compare:
        lines.append(
            "The question compares two versions of a rule. This page is one of those versions. "
            "Give only the value that THIS page sets for that rule. Ignore the other version."
        )
    else:
        lines.append("Give a short, direct answer with the exact value and its unit, as printed on the page.")
    lines += [
        "If the page says nothing about that rule, reply exactly: not found",
        f"Question: {question}",
        f"Evidence:\n{chunk.text[:3000]}",
    ]
    return "\n\n".join(lines)


def fix_rupee_misread(text: str) -> str:
    """Patram sometimes reads INR before a number as "RIR" or "₹R"."""
    return _RUPEE_MISREAD_RE.sub("INR", text)


def clean_step_answer(raw: str) -> str | None:
    """Drop citations, fix a misread INR before a number, and turn a miss into None."""
    text = fix_rupee_misread(_CITATION_RE.sub("", raw)).strip()
    return None if not text or _MISSING_RE.search(text) else text


def step_key(prompt: str, page_id: str) -> str:
    """Key one recorded model reply by its page and exact prompt."""
    return f"{page_id}|{hashlib.sha1(prompt.encode('utf-8')).hexdigest()[:16]}"


def replay_steps(store: CacheStore) -> AskPage:
    """Answer from recorded model replies, so scores can be recomputed without a GPU."""

    def ask(prompt: str, chunk: Chunk) -> str:
        record = store.get_answer(STEP_STORE, step_key(prompt, chunk.page_id))
        if record is None:
            raise KeyError(f"No recorded Patram reply for page '{chunk.page_id}'.")
        return str(record["raw_answer"])

    return ask


def record_steps(store: CacheStore, model: PatramAnswerer) -> AskPage:
    """Ask the model, and keep every reply in the store."""

    def ask(prompt: str, chunk: Chunk) -> str:
        key = step_key(prompt, chunk.page_id)
        if not store.has_answer(STEP_STORE, key):
            store.put_answer(STEP_STORE, key, {"page_id": chunk.page_id, "raw_answer": model.generate(prompt, chunk.image_path)})
        return str(store.get_answer(STEP_STORE, key)["raw_answer"])

    return ask


def _cite(chunk: Chunk | PageInput) -> Citation:
    return Citation(circular_no=chunk.circular_no, page_num=chunk.page_num, page_id=chunk.page_id, image_path=chunk.image_path)


class SteppedPatramAnswerer(Answerer):
    """Writes answers with Patram, one page and one simple question at a time."""

    name = STEP_STORE

    def __init__(self, ask: AskPage | None = None, model: PatramAnswerer | None = None) -> None:
        self.model = model or PatramAnswerer()
        self.ask = ask or record_steps(CacheStore(), self.model)

    def _ask(self, question: str, chunk: Chunk, compare: bool) -> str | None:
        return clean_step_answer(self.ask(build_step_prompt(question, chunk, compare), chunk))

    def _earlier_value(
        self, question: str, circular_no: str, chain: SupersessionChain, pages: Mapping[str, list[PageInput]]
    ) -> tuple[str | None, Citation | None]:
        """Ask the same question on the best page of the version just before."""
        query = to_english_query(question)[0]
        for link in chain.predecessors(circular_no):
            ranked = sorted(pages.get(link.target_circular, []), key=lambda p: -best_line_and_value(p.text, query)[2])
            for page in ranked:
                chunk = Chunk(page.page_id, page.circular_no, page.page_id, page.page_num, page.text, "page", image_path=page.image_path)
                if value := self._ask(question, chunk, compare=True):
                    return value, _cite(page)
        return None, None

    def answer(
        self,
        question: str,
        hits: list[RetrievalHit],
        chain: SupersessionChain,
        as_of: date | None = None,
        pages_by_circular: Mapping[str, list[PageInput]] | None = None,
        page_quality: Mapping[str, PageQuality] | None = None,
    ) -> AnswerResult:
        asked = strip_as_of_clause(question)
        compare = is_change_question(asked)
        for hit in hits[:MAX_PAGES]:
            value = self._ask(asked, hit.chunk, compare)
            if value is None:
                continue
            circular_no = hit.chunk.circular_no
            old, old_cite = self._earlier_value(asked, circular_no, chain, pages_by_circular or {}) if compare else (None, None)
            note = format_uncertainty_note(chain, circular_no)
            text = f"{value} (earlier: {old})" if old else value
            return AnswerResult(
                answer=f"{text} ({note})" if note else text,
                citations=(_cite(hit.chunk),) + ((old_cite,) if old_cite else ()),
                replaced_value=old,
                replaced_citation=old_cite,
                source_circular=circular_no,
                source_status=hit.status,
                evidence=hit.chunk.text[:400],
                chain_uncertain=bool(note),
                uncertainty_note=note,
            )
        return AnswerResult(answer="not found", is_not_found=True)

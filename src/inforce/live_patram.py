"""Show what Patram itself answered, from replies recorded on a GPU.

Patram answered the 120 questions of the first test, one page image at a time. When a visitor asks
about the same rule, in any wording, its recorded reply can be shown without a GPU.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from typing import Any

from inforce.answer.base import strip_as_of_clause
from inforce.answer.stepped import SteppedPatramAnswerer, is_change_question, replay_steps
from inforce.everyday import rule_names
from inforce.hindi import to_english_query
from inforce.links.chain import SupersessionChain
from inforce.models import AnswerResult
from inforce.readers.cached import CacheStore
from inforce.retrieve.chunkers import PageInput
from inforce.retrieve.retriever import CircularRetriever


class RecordedPatram:
    """Finds the recorded question about the same rule and replays Patram's reply."""

    def __init__(
        self, store: CacheStore, chain: SupersessionChain, pages: dict[str, list[PageInput]], retriever: CircularRetriever
    ) -> None:
        self.chain = chain
        self.pages = pages
        self.retriever = retriever
        self.answerer = SteppedPatramAnswerer(replay_steps(store))
        self.by_text: dict[str, list[str]] = {}
        self.by_rule: dict[tuple[str, bool], list[str]] = {}

    def learn(self, questions: Iterable[tuple[str, str]]) -> None:
        """Index recorded questions by their words and by the rule named in their evidence line."""
        for question, evidence in questions:
            asked = strip_as_of_clause(question)
            self.by_text.setdefault(asked.lower(), []).append(asked)
            for name in rule_names([evidence])[:1]:
                self.by_rule.setdefault((name, is_change_question(asked)), []).append(asked)

    def answer(self, question: str, simple: AnswerResult, as_of: date | None) -> dict[str, Any] | None:
        """Patram's own answer with its page, or None when it was never asked about this rule and date."""
        if simple.is_not_found:
            return None
        asked = strip_as_of_clause(question)
        recorded = self.by_text.get(asked.lower(), [])
        if not recorded and (names := rule_names([simple.evidence])):
            recorded = self.by_rule.get((names[0], is_change_question(asked)), [])
        # Each reply was recorded for one exact wording on one page, so try each wording for this date.
        for wording in dict.fromkeys(recorded):
            if found := self._replay(wording, as_of):
                return found
        return None

    def _replay(self, recorded: str, as_of: date | None) -> dict[str, Any] | None:
        query = to_english_query(recorded)[0]
        hits = self.retriever.search(query=query, top_k=5, as_of=as_of, filter_superseded=True)
        try:
            result = self.answerer.answer(recorded, hits, self.chain, as_of=as_of, pages_by_circular=self.pages)
        except KeyError:
            return None
        cited = result.citations[0] if result.citations else None
        return {
            "answer": result.answer,
            "document": cited.circular_no if cited else None,
            "page": int(cited.page_num) if cited else None,
            "asked": recorded,
        }

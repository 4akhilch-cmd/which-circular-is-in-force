"""CPU-only extractive baseline answerer (PatramAnswerer is the default for real use)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from datetime import date

from inforce.answer.base import Answerer, format_uncertainty_note
from inforce.answer.candidates import best_line_and_value, query_concept_groups
from inforce.links.chain import SupersessionChain
from inforce.models import AnswerResult, Citation, RetrievalHit
from inforce.quality import UNREADABLE_ANSWER, PageQuality
from inforce.retrieve.bm25 import tokenize
from inforce.retrieve.chunkers import PageInput

_WHAT_CHANGED_RE = re.compile(
    r"\b(what\s+changed|how\s+did|changed\s+from|replaced|previous\s+value|revised\s+from|superseded\s+value)\b",
    re.IGNORECASE,
)


def _corpus_boilerplate_tokens(
    chain: SupersessionChain,
    pages_by_circular: Mapping[str, list[PageInput]] | None,
) -> set[str]:
    """Identify corpus-wide boilerplate tokens dynamically from discovered document text."""
    boilerplate: set[str] = set()
    cno_list = list(chain.circulars.keys())
    if len(cno_list) >= 3:
        prefix_counts = Counter(cno.split("/")[0].lower() for cno in cno_list if "/" in cno)
        for prefix, cnt in prefix_counts.items():
            if cnt / len(cno_list) >= 0.5:
                boilerplate.add(prefix)

    if pages_by_circular and len(pages_by_circular) >= 3:
        doc_freq: Counter[str] = Counter()
        for pages in pages_by_circular.values():
            doc_tokens: set[str] = set()
            for page in pages:
                doc_tokens.update(tokenize(page.text))
            for tok in doc_tokens:
                doc_freq[tok] += 1
        n_docs = len(pages_by_circular)
        for tok, cnt in doc_freq.items():
            if cnt / n_docs >= 0.70:
                boilerplate.add(tok)
    return boilerplate


def find_replaced_value(
    question: str,
    current_circular: str,
    current_value: str | None,
    chain: SupersessionChain,
    pages_by_circular: Mapping[str, list[PageInput]] | None,
    extra_generic: set[str] | None = None,
) -> tuple[str | None, Citation | None]:
    """Inspect predecessor documents in the chain to find the replaced value or line."""
    if not pages_by_circular:
        return None, None
    visited: set[str] = {current_circular}
    queue = [link.target_circular for link in chain.predecessors(current_circular)]

    while queue:
        pred_cno = queue.pop(0)
        if pred_cno in visited:
            continue
        visited.add(pred_cno)
        pred_pages = pages_by_circular.get(pred_cno, [])
        best_val: str | None = None
        best_score = -1e9
        best_page: PageInput | None = None
        for page in pred_pages:
            line, val, score = best_line_and_value(
                page.text, question, extra_generic=extra_generic
            )
            picked = val if val is not None else (line or None)
            if picked is not None and score > best_score:
                best_val = picked
                best_score = score
                best_page = page
        if best_val and best_page and (
            current_value is None or best_val.lower() != current_value.lower()
        ):
            return best_val, Citation(
                circular_no=pred_cno,
                page_num=best_page.page_num,
                page_id=best_page.page_id,
                image_path=best_page.image_path,
            )
        for older in chain.predecessors(pred_cno):
            queue.append(older.target_circular)
    return None, None


_find_replaced_value = find_replaced_value


class ExtractiveBaselineAnswerer(Answerer):
    """Rule-based CPU extractive baseline (use PatramAnswerer for real multimodal QA)."""

    name = "extractive_cpu_baseline"

    def __init__(
        self,
        min_bm25_score: float = 3.5,
        min_salient_coverage: float = 0.45,
    ) -> None:
        self.min_bm25_score = min_bm25_score
        self.min_salient_coverage = min_salient_coverage

    def _concept_coverage(
        self,
        question: str,
        evidence_texts: list[str],
        extra_generic: set[str] | None = None,
    ) -> float:
        groups = query_concept_groups(question, extra_generic=extra_generic)
        if not groups:
            return 1.0
        doc_tokens: set[str] = set()
        for txt in evidence_texts:
            doc_tokens.update(tokenize(txt))
        matched = sum(1 for g in groups if g & doc_tokens)
        return matched / len(groups)

    def _select_best_evidence(
        self,
        question: str,
        primary_cno: str,
        hits: list[RetrievalHit],
        pages_by_circular: Mapping[str, list[PageInput]] | None,
        boilerplate: set[str],
    ) -> tuple[Citation | None, str, str | None, str]:
        """Select the highest-scoring evidence sentence/row from the winning document."""
        primary_hits = [h for h in hits if h.chunk.circular_no == primary_cno]
        hit_pages = {h.chunk.page_num: h.score for h in primary_hits}
        status = primary_hits[0].status if primary_hits else "unknown"

        sources: list[tuple[Citation, str, float]] = []
        if pages_by_circular and primary_cno in pages_by_circular:
            for page in pages_by_circular[primary_cno]:
                cit = Citation(
                    circular_no=primary_cno,
                    page_num=page.page_num,
                    page_id=page.page_id,
                    image_path=page.image_path,
                )
                sources.append((cit, page.text, hit_pages.get(page.page_num, 0.0)))
        else:
            for hit in primary_hits:
                cit = Citation(
                    circular_no=hit.chunk.circular_no,
                    page_num=hit.chunk.page_num,
                    page_id=hit.chunk.page_id,
                    image_path=hit.chunk.image_path,
                )
                sources.append((cit, hit.chunk.text, hit.score))

        chosen_cit: Citation | None = None
        best_line = ""
        best_val: str | None = None
        best_score = -1e9

        for cit, text, bm25_bonus in sources:
            line, val, line_score = best_line_and_value(
                text, question, extra_generic=boilerplate
            )
            combined = line_score + min(bm25_bonus, 20.0) * 0.05
            if combined > best_score:
                best_score = combined
                chosen_cit = cit
                best_line = line
                best_val = val

        return chosen_cit, best_line, best_val, status

    def _unreadable_result(
        self,
        citation: Citation,
        pq: PageQuality,
        primary_cno: str,
        status: str,
        evidence: str,
    ) -> AnswerResult:
        return AnswerResult(
            answer=UNREADABLE_ANSWER,
            citations=(citation,),
            is_not_found=False,
            source_circular=primary_cno,
            source_status=status,
            evidence=evidence,
            is_unreadable=True,
            review_reasons=pq.reasons,
        )

    def answer(
        self,
        question: str,
        hits: list[RetrievalHit],
        chain: SupersessionChain,
        as_of: date | None = None,
        pages_by_circular: Mapping[str, list[PageInput]] | None = None,
        page_quality: Mapping[str, PageQuality] | None = None,
    ) -> AnswerResult:
        if not hits:
            return AnswerResult(answer="not found", is_not_found=True)

        boilerplate = _corpus_boilerplate_tokens(chain, pages_by_circular)
        top_hit = hits[0]
        primary_cno = top_hit.chunk.circular_no

        if pages_by_circular and primary_cno in pages_by_circular:
            grounding_texts = [p.text for p in pages_by_circular[primary_cno]]
        else:
            grounding_texts = [h.chunk.text for h in hits if h.chunk.circular_no == primary_cno]

        n_docs = len(pages_by_circular) if pages_by_circular else len(chain.circulars)
        eff_min_bm25 = self.min_bm25_score if n_docs >= 6 else min(self.min_bm25_score, 0.3)
        coverage = self._concept_coverage(question, grounding_texts, extra_generic=boilerplate)
        if top_hit.score < eff_min_bm25 or coverage < self.min_salient_coverage:
            if page_quality:
                top_pq = page_quality.get(top_hit.chunk.page_id)
                if (
                    top_pq is not None
                    and not top_pq.readable
                    and top_hit.score >= self.min_bm25_score * 1.5
                    and coverage >= 0.25
                ):
                    cit = Citation(
                        circular_no=primary_cno,
                        page_num=top_hit.chunk.page_num,
                        page_id=top_hit.chunk.page_id,
                        image_path=top_hit.chunk.image_path,
                    )
                    return self._unreadable_result(cit, top_pq, primary_cno, top_hit.status, "")
            return AnswerResult(answer="not found", is_not_found=True)

        citation, best_line, best_val, status = self._select_best_evidence(
            question=question,
            primary_cno=primary_cno,
            hits=hits,
            pages_by_circular=pages_by_circular,
            boilerplate=boilerplate,
        )
        if citation is None or (best_val is None and not best_line):
            return AnswerResult(answer="not found", is_not_found=True)

        if page_quality:
            pq = page_quality.get(citation.page_id)
            if pq is not None and not pq.readable:
                return self._unreadable_result(citation, pq, primary_cno, status, best_line)

        replaced_val, replaced_cit = find_replaced_value(
            question=question,
            current_circular=primary_cno,
            current_value=best_val,
            chain=chain,
            pages_by_circular=pages_by_circular,
            extra_generic=boilerplate,
        )

        answer_text = best_val if best_val is not None else best_line
        if _WHAT_CHANGED_RE.search(question) and replaced_val and best_val:
            answer_text = f"{best_val} (replaced {replaced_val})"

        uncertainty_note = format_uncertainty_note(chain, primary_cno)
        chain_uncertain = bool(uncertainty_note)
        if chain_uncertain:
            answer_text = f"{answer_text} ({uncertainty_note})"

        citations = (citation,) if replaced_cit is None else (citation, replaced_cit)
        return AnswerResult(
            answer=answer_text,
            citations=citations,
            replaced_value=replaced_val,
            replaced_citation=replaced_cit,
            is_not_found=False,
            source_circular=primary_cno,
            source_status=status,
            evidence=best_line,
            chain_uncertain=chain_uncertain,
            uncertainty_note=uncertainty_note,
        )


# Backwards-compatible alias; prefer ExtractiveBaselineAnswerer for clarity.
ExtractiveAnswerer = ExtractiveBaselineAnswerer

"""Unified retriever with BM25, optional multilingual dense + RRF, and status filter."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from inforce.links.chain import SupersessionChain
from inforce.models import Chunk, RetrievalHit
from inforce.retrieve.bm25 import BM25Index
from inforce.retrieve.dense import DEFAULT_DENSE_MODEL, DenseIndex


def reciprocal_rank_fusion(
    score_lists: Sequence[Sequence[float]],
    k: int = 60,
) -> list[float]:
    """Fuse multiple ranker score lists via Reciprocal Rank Fusion (1 / (k + rank))."""
    if not score_lists:
        return []
    n_docs = len(score_lists[0])
    fused = [0.0] * n_docs
    for scores in score_lists:
        ranked = [idx for idx, val in enumerate(scores) if val > 0.0]
        ranked.sort(key=lambda idx: scores[idx], reverse=True)
        for rank, idx in enumerate(ranked, start=1):
            fused[idx] += 1.0 / (k + rank)
    return fused


class CircularRetriever:
    """Retrieves chunks using BM25 (+ optional dense RRF) with optional status filtering."""

    def __init__(
        self,
        chunks: list[Chunk],
        chain: SupersessionChain,
        use_dense: bool = False,
        dense_model: str = DEFAULT_DENSE_MODEL,
        dense_index: DenseIndex | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.chain = chain
        self.rrf_k = rrf_k
        texts = [c.text for c in chunks]
        self.bm25 = BM25Index(texts)
        if dense_index is not None:
            self.dense: DenseIndex | None = dense_index
        elif use_dense:
            self.dense = DenseIndex(texts, model_name=dense_model)
        else:
            self.dense = None

    def _combined_scores(self, query: str) -> list[float]:
        bm25_scores = self.bm25.score_all(query)
        if self.dense is None:
            return bm25_scores
        dense_scores = self.dense.score_all(query)
        return reciprocal_rank_fusion([bm25_scores, dense_scores], k=self.rrf_k)

    def search(
        self,
        query: str,
        top_k: int = 5,
        as_of: date | None = None,
        filter_superseded: bool = True,
    ) -> list[RetrievalHit]:
        """Search chunks, optionally excluding superseded / not-yet-effective circulars."""
        scores = self._combined_scores(query)
        ranked: list[RetrievalHit] = []

        for chunk, raw_score in zip(self.chunks, scores):
            if raw_score <= 0.0:
                continue
            status = self.chain.status(chunk.circular_no, as_of=as_of)
            if filter_superseded and status in {"superseded", "repealed", "not_yet_effective"}:
                continue
            adj_score = raw_score
            if filter_superseded:
                if status == "current":
                    adj_score *= 1.15
                if chunk.chunk_type == "table":
                    adj_score *= 1.05
            ranked.append(RetrievalHit(chunk=chunk, score=adj_score, status=status))

        ranked.sort(key=lambda h: h.score, reverse=True)
        return ranked[:top_k]

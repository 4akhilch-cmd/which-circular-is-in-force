"""Optional multilingual dense retriever (default: BAAI/bge-m3) behind `[dense]`."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

DEFAULT_DENSE_MODEL = "BAAI/bge-m3"


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    return [float(v) / norm for v in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class DenseIndex:
    """Cosine-similarity dense index using sentence-transformers or an injected encoder."""

    def __init__(
        self,
        documents: list[str],
        model_name: str = DEFAULT_DENSE_MODEL,
        encoder: Callable[[list[str]], Sequence[Sequence[float]]] | None = None,
    ) -> None:
        self.model_name = model_name
        self._encoder = encoder
        self._np: Any = None
        self._model: Any = None
        self._py_embeddings: list[list[float]] = []
        self._embeddings: Any = None

        if encoder is not None:
            vecs = encoder(documents) if documents else []
            self._py_embeddings = [_l2_normalize(v) for v in vecs]
            return

        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "DenseIndex requires optional dependencies: pip install -e .[dense]"
            ) from exc

        self._np = np
        self._model = SentenceTransformer(model_name)
        self._embeddings = self._encode_st(documents)

    def _encode_st(self, texts: list[str]) -> Any:
        if not texts:
            return self._np.zeros((0, 1), dtype="float32")
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return self._np.asarray(vecs, dtype="float32")

    def score_all(self, query: str) -> list[float]:
        """Return cosine similarity for each indexed document against `query`."""
        if self._encoder is not None:
            if not self._py_embeddings:
                return []
            q_vec = _l2_normalize(self._encoder([query])[0])
            return [_dot(doc_vec, q_vec) for doc_vec in self._py_embeddings]
        if len(self._embeddings) == 0:
            return []
        q_vec = self._encode_st([query])[0]
        sims = self._embeddings @ q_vec
        return [float(x) for x in sims]

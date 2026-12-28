"""Pure-Python Okapi BM25 with generic Unicode tokenization."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[./\-][A-Za-z0-9]+)*|(?:[^\W\d_]|[\u0300-\u036F\u0900-\u0D7F])+(?:-(?:[^\W\d_]|[\u0300-\u036F\u0900-\u0D7F])+)*",
    re.UNICODE,
)

_STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "a", "an", "of", "for", "to", "in",
        "on", "at", "by", "as", "be", "with", "from", "that", "this", "what",
        "which", "who", "whom", "whose", "when", "where", "why", "how",
        "does", "do", "did", "can", "could", "should", "would", "shall", "will",
        "and", "or", "not", "it", "its", "their", "there", "these", "those",
        "under", "into", "about", "between", "after", "before", "during",
    }
)


def singularize(token: str) -> str:
    """Apply light English singularization to a lowercase alphanumeric token."""
    if len(token) <= 4 or not token.isascii() or not token.isalpha():
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith(("ches", "shes", "xes", "zes", "sses")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Tokenize Unicode text into lowercase content terms without domain word lists."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if "/" in tok or "-" in tok:
            for part in re.split(r"[/\-]", tok):
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def query_concept_groups(text: str) -> list[set[str]]:
    """Group query terms with their morphological variants for overlap scoring."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    groups: list[set[str]] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        group = {tok, singularize(tok)}
        if "/" in tok or "-" in tok:
            for part in re.split(r"[/\-]", tok):
                if part and part not in _STOPWORDS:
                    group.add(part)
                    group.add(singularize(part))
        groups.append(group)
    return groups


class BM25Index:
    """Okapi BM25 lexical index over a list of documents."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc in documents:
            toks = tokenize(doc)
            tf = Counter(toks)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self._avgdl = sum(self._doc_lens) / self.doc_count if self.doc_count else 1.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Score every indexed document against the query."""
        q_tokens = tokenize(query)
        if not q_tokens or self.doc_count == 0:
            return [0.0] * self.doc_count

        scores = [0.0] * self.doc_count
        for idx, tf_map in enumerate(self._doc_freqs):
            dl = self._doc_lens[idx]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
            total = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + denom_norm)
            scores[idx] = total
        return scores

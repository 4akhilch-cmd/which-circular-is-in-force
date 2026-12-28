"""Shared benchmark models, stratified document splitting, manifests, and Hindi pairing."""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

_WS_RE = re.compile(r"\s+")
_PAGE_CITATION_RE = re.compile(r"\s*\[[^\[\]]*\bp\.\s*\d+[^\[\]]*\]")
UNANSWERABLE_STRINGS = frozenset({
    "",
    "not found",
    "not answerable",
    "unanswerable",
    "cannot be determined",
    "none",
    "n/a",
})


class HasDocId(Protocol):
    example_id: str
    doc_id: str


TExample = TypeVar("TExample", bound=HasDocId)


@dataclass(frozen=True)
class BenchmarkExample:
    """Unified question record shared across public benchmarks."""

    example_id: str
    doc_id: str
    question: str
    answers: tuple[str, ...]
    evidence_pages: tuple[int, ...]
    stratum: str = "default"
    answer_format: str = "Str"
    is_unanswerable: bool = False
    page_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkPage:
    """Page image metadata tied to a benchmark document."""

    doc_id: str
    page_id: str
    page_num: int
    image_path: str
    title: str = ""


@dataclass(frozen=True)
class BenchmarkPrediction:
    """System prediction for a benchmark question."""

    example_id: str
    prediction: str
    retrieved_pages: tuple[tuple[str, int], ...] = ()
    citations: tuple[tuple[str, int], ...] = ()
    is_not_found: bool = False


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for fair benchmark comparison."""
    return _WS_RE.sub(" ", text.strip().lower())


def strip_page_citations(text: str) -> str:
    """Drop page references such as "[report.pdf, p. 6]", which are scored on their own, not as answer text."""
    return _PAGE_CITATION_RE.sub("", text).strip()


def is_abstain_text(text: str) -> bool:
    """Return True if text expresses abstention / unanswerable."""
    return normalize_text(text).strip(".!?'\"") in UNANSWERABLE_STRINGS


def _doc_stratum(items: Sequence[Any]) -> str:
    labels: list[str] = []
    for item in items:
        label = getattr(item, "stratum", None) or getattr(item, "doc_type", None) or ""
        if label:
            labels.append(str(label))
    if labels:
        return Counter(labels).most_common(1)[0][0]
    if any(getattr(x, "is_unanswerable", False) for x in items):
        return "has_unanswerable"
    return "default"


def select_stratified_doc_subset(
    examples: Sequence[TExample],
    limit_docs: int | None = None,
    seed: int = 42,
) -> list[TExample]:
    """Select a deterministic, stratified subset of whole documents by fixed seed."""
    by_doc: dict[str, list[TExample]] = defaultdict(list)
    for ex in examples:
        by_doc[ex.doc_id].append(ex)

    all_docs = sorted(by_doc.keys())
    if limit_docs is None or limit_docs >= len(all_docs):
        return [ex for d in all_docs for ex in by_doc[d]]
    if limit_docs <= 0:
        return []

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for doc_id in all_docs:
        by_stratum[_doc_stratum(by_doc[doc_id])].append(doc_id)

    rng = random.Random(seed)
    strata = sorted(by_stratum.keys())
    for st in strata:
        rng.shuffle(by_stratum[st])

    chosen: list[str] = []
    while len(chosen) < limit_docs:
        progressed = False
        for st in strata:
            if by_stratum[st] and len(chosen) < limit_docs:
                chosen.append(by_stratum[st].pop(0))
                progressed = True
        if not progressed:
            break

    return [ex for doc_id in sorted(chosen) for ex in by_doc[doc_id]]


def split_dev_test_by_document(
    examples: Sequence[TExample],
    dev_ratio: float = 0.5,
    seed: int = 42,
) -> tuple[list[TExample], list[TExample]]:
    """Split examples into (dev, test) strictly BY DOCUMENT with stratification."""
    if not 0.0 <= dev_ratio <= 1.0:
        raise ValueError(f"dev_ratio must be in [0, 1], got {dev_ratio}")
    by_doc: dict[str, list[TExample]] = defaultdict(list)
    for ex in examples:
        by_doc[ex.doc_id].append(ex)

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for doc_id in sorted(by_doc.keys()):
        by_stratum[_doc_stratum(by_doc[doc_id])].append(doc_id)

    rng = random.Random(seed)
    dev_docs: set[str] = set()
    test_docs: set[str] = set()
    for st in sorted(by_stratum.keys()):
        docs = list(by_stratum[st])
        rng.shuffle(docs)
        n_dev = int(round(len(docs) * dev_ratio))
        if len(docs) >= 2 and 0.0 < dev_ratio < 1.0:
            n_dev = max(1, min(len(docs) - 1, n_dev))
        dev_docs.update(docs[:n_dev])
        test_docs.update(docs[n_dev:])

    dev = [ex for doc_id in sorted(dev_docs) for ex in by_doc[doc_id]]
    test = [ex for doc_id in sorted(test_docs) for ex in by_doc[doc_id]]
    return dev, test


def write_manifest(
    path: str | Path,
    benchmark: str,
    seed: int,
    dev_examples: Sequence[HasDocId],
    test_examples: Sequence[HasDocId],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a deterministic subset & dev/test split manifest JSON file."""
    dev_docs = sorted({ex.doc_id for ex in dev_examples})
    test_docs = sorted({ex.doc_id for ex in test_examples})
    overlap = sorted(set(dev_docs) & set(test_docs))
    if overlap:
        raise ValueError(f"Dev/test document leakage detected: {overlap[:5]}")
    payload: dict[str, Any] = {
        "benchmark": benchmark,
        "seed": seed,
        "split_unit": "document",
        "docs": {"dev": dev_docs, "test": test_docs},
        "example_ids": {
            "dev": [ex.example_id for ex in dev_examples],
            "test": [ex.example_id for ex in test_examples],
        },
        "counts": {
            "dev_docs": len(dev_docs),
            "test_docs": len(test_docs),
            "dev_examples": len(dev_examples),
            "test_examples": len(test_examples),
        },
    }
    if extra:
        payload.update(dict(extra))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a previously written benchmark split manifest."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_json_records(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if raw.startswith("[") or (raw.startswith("{") and "\n" not in raw):
        return json.loads(raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def load_paired_hindi_questions(path: str | Path) -> dict[str, str]:
    """Load a user-supplied paired Hindi question file keyed by example_id (no auto-translation)."""
    data = _read_json_records(Path(path))
    if isinstance(data, dict):
        if "questions" in data and isinstance(data["questions"], list):
            data = data["questions"]
        else:
            return {str(k): str(v).strip() for k, v in data.items() if str(v).strip()}
    if not isinstance(data, list):
        raise ValueError(f"Unsupported Hindi questions format in {path}: expected list or dict.")

    paired: dict[str, str] = {}
    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} in {path} is not a JSON object.")
        ex_id = row.get("example_id") or row.get("id") or row.get("question_id")
        q_hi = row.get("question_hi") or row.get("hindi_question") or row.get("question")
        if not ex_id or not q_hi:
            found = sorted(row.keys())
            raise ValueError(
                f"Paired Hindi row {idx} missing 'example_id' or 'question_hi'. "
                f"Fields found: {found}"
            )
        paired[str(ex_id)] = str(q_hi).strip()
    return paired

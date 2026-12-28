"""Defensive loader for MP-DocVQA (HF: lmms-lab/MP-DocVQA, validation split parquet).

IMPORTANT LICENCE NOTICE: Do not assume a licence offline. Check the dataset card at
https://huggingface.co/datasets/lmms-lab/MP-DocVQA before downloading or redistributing.
"""

from __future__ import annotations

import ast
import io
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from inforce.benchmarks.common import BenchmarkExample, BenchmarkPage, is_abstain_text

MP_DOCVQA_DATASET_ID = "lmms-lab/MP-DocVQA"
MP_DOCVQA_LICENSE_NOTE = (
    "Licence to check (not verified offline): inspect the dataset card at "
    "https://huggingface.co/datasets/lmms-lab/MP-DocVQA for current terms "
    "and licensing before downloading or redistributing."
)

_QUESTION_KEYS = ("question", "query")
_ANSWER_KEYS = ("answers", "answer")
_ANSWER_PAGE_ZERO_KEYS = ("answer_page_idx", "answer_page_index")
_ANSWER_PAGE_ONE_KEYS = ("answer_page", "evidence_page")
_IMAGE_LIST_KEYS = ("images", "page_images", "pages")
_NUMBERED_IMAGE_RE = re.compile(r"^image_(\d+)$")


def _first_present(row: Mapping[str, Any], candidates: Sequence[str]) -> tuple[str | None, Any]:
    for key in candidates:
        if key in row and row[key] is not None:
            return key, row[key]
    return None, None


def _extract_image_entries(row: Mapping[str, Any]) -> tuple[list[Any], bool]:
    """Extract page images from list columns or HF numbered `image_1..image_N` columns."""
    list_key, list_val = _first_present(row, _IMAGE_LIST_KEYS)
    if list_key is not None and isinstance(list_val, (list, tuple)):
        return [item for item in list_val if item is not None], True
    numbered = [
        (int(m.group(1)), val)
        for key, val in row.items()
        if (m := _NUMBERED_IMAGE_RE.match(str(key)))
    ]
    if numbered:
        numbered.sort(key=lambda pair: pair[0])
        return [val for _, val in numbered if val is not None], True
    return [], False


def _validate_row_fields(row: Mapping[str, Any], index: int) -> dict[str, Any]:
    """Validate required MP-DocVQA fields defensively, listing found fields on error."""
    found = sorted(str(k) for k in row.keys())
    missing: list[str] = []
    q_key, question = _first_present(row, _QUESTION_KEYS)
    if q_key is None or not str(question).strip():
        missing.append(f"question (expected {_QUESTION_KEYS})")
    a_key, answers = _first_present(row, _ANSWER_KEYS)
    if a_key is None:
        missing.append(f"answer list (expected {_ANSWER_KEYS})")
    p0_key, p0_val = _first_present(row, _ANSWER_PAGE_ZERO_KEYS)
    p1_key, p1_val = _first_present(row, _ANSWER_PAGE_ONE_KEYS)
    if p0_key is None and p1_key is None:
        missing.append(f"answer page (expected {_ANSWER_PAGE_ZERO_KEYS + _ANSWER_PAGE_ONE_KEYS})")
    images, has_img_col = _extract_image_entries(row)
    if not has_img_col or not images:
        missing.append(f"page images (expected {_IMAGE_LIST_KEYS} or image_1..image_N)")
    if missing:
        raise ValueError(f"MP-DocVQA row {index} failed schema check. Missing: {'; '.join(missing)}. Fields found: {found}")
    page_num = int(p0_val) + 1 if p0_key is not None else int(p1_val)
    return {"question": str(question).strip(), "answers": answers, "page_num": page_num, "images": images, "found": found}


def _parse_answer_list(raw: Any) -> tuple[tuple[str, ...], bool]:
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("["):
            try:
                raw = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                raw = [stripped]
        else:
            raw = [stripped]
    items = [str(x).strip() for x in (raw if isinstance(raw, (list, tuple)) else [raw]) if str(x).strip()]
    if not items or all(is_abstain_text(x) for x in items):
        return ("Not answerable",), True
    return tuple(dict.fromkeys(items)), False


def _materialize_image(entry: Any, target_path: Path, base_dir: Path | None = None) -> str:
    """Resolve an image path string or write PIL/bytes/HF-image dict to `target_path`."""
    if isinstance(entry, (str, Path)):
        path = Path(entry)
        return str(path if (path.is_absolute() or base_dir is None) else base_dir / path)
    if target_path.exists():
        return str(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(entry, Image.Image):
        entry.convert("RGB").save(target_path)
        return str(target_path)
    if isinstance(entry, Mapping):
        if entry.get("bytes"):
            with Image.open(io.BytesIO(entry["bytes"])) as img:
                img.convert("RGB").save(target_path)
            return str(target_path)
        if entry.get("path"):
            return _materialize_image(entry["path"], target_path, base_dir=base_dir)
    if isinstance(entry, (bytes, bytearray)):
        with Image.open(io.BytesIO(entry)) as img:
            img.convert("RGB").save(target_path)
        return str(target_path)
    raise ValueError(f"Unsupported MP-DocVQA page image entry type: {type(entry).__name__}")


def _page_count_stratum(num_pages: int) -> str:
    return "1_page" if num_pages <= 1 else ("2_4_pages" if num_pages <= 4 else "5plus_pages")


def _resolve_doc_id(row: Mapping[str, Any], index: int) -> str:
    for key in ("doc_id", "docId", "ucsf_document_id", "document_id"):
        if row.get(key):
            return str(row[key])
    page_ids = row.get("page_ids")
    if isinstance(page_ids, (list, tuple)) and page_ids:
        first = str(page_ids[0])
        return first.split("_p")[0] if "_p" in first else first
    return f"mpdoc_{index:05d}"


def _parse_single_mp_row(
    row: Mapping[str, Any],
    idx: int,
    out_dir: Path,
    base_dir: Path | None,
    pages_by_key: dict[tuple[str, int], BenchmarkPage],
) -> BenchmarkExample:
    parsed = _validate_row_fields(row, idx)
    doc_id = _resolve_doc_id(row, idx)
    ex_id = str(row.get("questionId") or row.get("question_id") or row.get("example_id") or f"{doc_id}::q{idx:05d}")
    answers, is_unans = _parse_answer_list(parsed["answers"])
    images = parsed["images"]
    raw_pids = row.get("page_ids") if isinstance(row.get("page_ids"), (list, tuple)) else []
    doc_page_ids: list[str] = []
    for p_idx, img_entry in enumerate(images, start=1):
        pid = str(raw_pids[p_idx - 1]) if p_idx - 1 < len(raw_pids) else f"{doc_id}_p{p_idx:02d}"
        doc_page_ids.append(pid)
        key = (doc_id, p_idx)
        if key not in pages_by_key:
            img_path = _materialize_image(img_entry, out_dir / f"{pid}.png", base_dir=base_dir)
            pages_by_key[key] = BenchmarkPage(doc_id, pid, p_idx, img_path, title=doc_id)
    ev_page = parsed["page_num"]
    if not is_unans and not (1 <= ev_page <= len(images)):
        raise ValueError(f"MP-DocVQA row {idx} out-of-range answer page {ev_page}/{len(images)}. Fields found: {parsed['found']}")
    return BenchmarkExample(
        ex_id, doc_id, parsed["question"], answers, () if is_unans else (ev_page,),
        str(row.get("stratum") or _page_count_stratum(len(images))), "Str", is_unans, tuple(doc_page_ids),
    )


def parse_mp_docvqa_rows(
    rows: Sequence[Mapping[str, Any]],
    pages_dir: str | Path,
    base_dir: Path | None = None,
) -> tuple[list[BenchmarkExample], list[BenchmarkPage]]:
    """Parse raw MP-DocVQA rows defensively into examples and deduplicated pages."""
    out_dir = Path(pages_dir)
    pages_by_key: dict[tuple[str, int], BenchmarkPage] = {}
    examples = [_parse_single_mp_row(row, idx, out_dir, base_dir, pages_by_key) for idx, row in enumerate(rows)]
    return examples, [pages_by_key[k] for k in sorted(pages_by_key.keys())]


def load_mp_docvqa_from_json(path: str | Path, pages_dir: str | Path) -> tuple[list[BenchmarkExample], list[BenchmarkPage]]:
    """Load MP-DocVQA examples from a local JSON or JSONL fixture."""
    src = Path(path)
    raw = src.read_text(encoding="utf-8").strip()
    if not raw:
        return [], []
    rows = json.loads(raw) if raw.startswith("[") else [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    return parse_mp_docvqa_rows(rows, pages_dir=pages_dir, base_dir=src.parent)


def load_mp_docvqa_parquet(parquet_path: str | Path, pages_dir: str | Path) -> tuple[list[BenchmarkExample], list[BenchmarkPage]]:
    """Load MP-DocVQA rows from local parquet file(s) using optional pyarrow or datasets."""
    target = Path(parquet_path)
    files = sorted(target.glob("*.parquet")) if target.is_dir() else [target]
    if not files:
        raise FileNotFoundError(f"No parquet files found at {target}")
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Reading MP-DocVQA parquet requires `pyarrow` or `datasets`: pip install -e .[benchmark]") from exc
        ds = load_dataset("parquet", data_files=[str(f) for f in files], split="train")
        return parse_mp_docvqa_rows([dict(r) for r in ds], pages_dir=pages_dir)
    rows: list[dict[str, Any]] = []
    for fp in files:
        rows.extend(pq.read_table(fp).to_pylist())
    return parse_mp_docvqa_rows(rows, pages_dir=pages_dir)


def load_mp_docvqa_from_hf(
    pages_dir: str | Path,
    split: str = "validation",
    dataset_id: str = MP_DOCVQA_DATASET_ID,
) -> tuple[list[BenchmarkExample], list[BenchmarkPage]]:
    """Load MP-DocVQA from Hugging Face datasets (only call when download is intended)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Loading MP-DocVQA from Hugging Face requires `datasets`: pip install -e .[benchmark]") from exc
    ds = load_dataset(dataset_id, split=split)
    return parse_mp_docvqa_rows([dict(r) for r in ds], pages_dir=pages_dir)

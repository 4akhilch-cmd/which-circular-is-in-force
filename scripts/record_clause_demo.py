"""Resumable Kaggle T4x2 recorder for the clause-level demo pair (<= 60 pages).

Default demo pair:
- Base:      data/rbi_probe/base/md_13057.html (21 rendered pages)
- Amendment: data/rbi_probe/rbi_13799.html     (10 rendered pages, effective 2027-04-01)
Total: 31 pages (well under the 60-page budget; all 9 amendment ops apply cleanly,
including clear future-effective word substitution on para 21, deletion on para 4(1),
and chapter rename on Chapter IV-B).

Usage on Kaggle T4x2:
    python scripts/record_clause_demo.py \
        --base data/rbi_probe/base/md_13057.html \
        --amendments data/rbi_probe/rbi_13799.html \
        --model-id bharatgenai/Patram1.5-7B \
        --output cache/clause_demo_cache.json

Then replay on CPU with no GPU:
    inforce clause data/rbi_probe/base/md_13057.html data/rbi_probe/rbi_13799.html \
        --para 21 --as-of 2027-01-15 --reader cache --cache cache/clause_demo_cache.json
"""

from __future__ import annotations

import argparse
import gc
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from inforce.clauses.reader_bridge import render_clause_document_pages
from inforce.readers.base import ModelLoadError, Reader
from inforce.readers.cached import CacheStore
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader

DEFAULT_BASE_HTML = REPO_ROOT / "data" / "rbi_probe" / "base" / "md_13057.html"
DEFAULT_AMEND_HTML = REPO_ROOT / "data" / "rbi_probe" / "rbi_13799.html"
DEFAULT_OUTPUT = REPO_ROOT / "cache" / "clause_demo_cache.json"
DEFAULT_RENDER_DIR = REPO_ROOT / "cache" / "clause_demo_pages"
DEFAULT_MAX_PAGES = 60


def build_patram_readers(
    names: Sequence[str],
    *,
    model_id: str,
    device_map: str = "auto",
    torch_dtype: str = "float16",
    max_new_tokens: int = 2048,
) -> list[Reader]:
    """Build Patram readers configured for Kaggle T4x2 (device_map='auto', float16)."""
    readers: list[Reader] = []
    for name in names:
        if name not in {"patram_markdown", "patram_ocr", "patram_json"}:
            raise ValueError(f"Unsupported reader '{name}'. Choose from patram_markdown, patram_ocr, patram_json.")
        readers.append(
            PatramReader(
                mode=name.split("_", 1)[1],
                model_id=model_id,
                max_new_tokens=max_new_tokens,
                device_map=device_map,
                torch_dtype=torch_dtype,
                share_model=True,
            )
        )
    return readers


def record_clause_demo_pages(
    doc_paths: Sequence[Path],
    readers: Sequence[Reader],
    *,
    render_dir: Path,
    cache_path: Path,
    max_pages: int = DEFAULT_MAX_PAGES,
    overwrite: bool = False,
    runtime_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render demo documents to PNGs and resumable-record reader outputs (atomic per page)."""
    rendered_entries: list[tuple[str, int, Path]] = []
    doc_summary: list[dict[str, Any]] = []
    for doc_path in doc_paths:
        img_paths, source_file = render_clause_document_pages(doc_path, out_dir=render_dir)
        doc_summary.append({"source_file": source_file, "pages": len(img_paths)})
        for idx, img_path in enumerate(img_paths, start=1):
            rendered_entries.append((source_file, idx, img_path))

    total_pages = len(rendered_entries)
    if total_pages > max_pages:
        raise ValueError(
            f"Demo page count ({total_pages}) exceeds --max-pages ({max_pages}). "
            "Select a smaller base + amendment pair."
        )

    store = CacheStore.load(cache_path) if cache_path.exists() else CacheStore()
    store.meta["simulated"] = False
    store.meta["purpose"] = "clause_demo"
    store.meta["documents"] = doc_summary
    store.meta["total_pages"] = total_pages
    if runtime_meta:
        store.meta["runtime"] = dict(runtime_meta)

    stats = {"total_pages": total_pages, "recorded": 0, "skipped": 0, "errors": 0}
    for reader in readers:
        pending = [
            entry for entry in rendered_entries
            if overwrite or not store.has(reader.name, entry[2].stem)
        ]
        if not pending:
            stats["skipped"] += total_pages
            continue
        if hasattr(reader, "load"):
            reader.load()

        for idx, (source_file, page_num, img_path) in enumerate(rendered_entries, start=1):
            page_id = img_path.stem
            if not overwrite and store.has(reader.name, page_id):
                stats["skipped"] += 1
                continue
            try:
                page_text = reader.read(img_path, page_id=page_id)
            except ModelLoadError:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"[ERROR] reader={reader.name} [{idx}/{total_pages}] {source_file} p.{page_num}: {exc}")
                stats["errors"] += 1
                continue
            store.put(page_text)
            store.save(cache_path)
            stats["recorded"] += 1
            print(f"[OK] reader={reader.name} [{idx}/{total_pages}] page={page_id}")

    store.save(cache_path)
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record resumable Patram reads for the clause-level demo pair (<= 60 pages, Kaggle T4x2)."
    )
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE_HTML, help="Base direction HTML or PNG folder.")
    parser.add_argument(
        "--amendments",
        type=Path,
        nargs="+",
        default=[DEFAULT_AMEND_HTML],
        help="Amending direction HTML file(s) or PNG folder(s).",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output resumable cache JSON path.")
    parser.add_argument("--render-dir", type=Path, default=DEFAULT_RENDER_DIR, help="Directory for rendered PNGs.")
    parser.add_argument("--readers", nargs="+", default=["patram_markdown"], help="Patram reader mode(s).")
    parser.add_argument("--model-id", "--model-dir", dest="model_id", default=DEFAULT_PATRAM_MODEL)
    parser.add_argument("--device-map", default="auto", help="Transformers device_map (default: auto for T4x2).")
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "bfloat16", "float32", "auto"],
        help="Torch dtype (default: float16 for Kaggle T4x2).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES, help="Hard cap on total pages (default: 60).")
    parser.add_argument("--overwrite", action="store_true", help="Re-read pages already present in cache.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    readers = build_patram_readers(
        args.readers,
        model_id=args.model_id,
        device_map=args.device_map,
        torch_dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
    )
    doc_paths = [args.base, *args.amendments]
    runtime_meta = {
        "model_id": args.model_id,
        "device_map": args.device_map,
        "torch_dtype": args.dtype,
        "max_new_tokens": args.max_new_tokens,
    }
    try:
        stats = record_clause_demo_pages(
            doc_paths,
            readers,
            render_dir=args.render_dir,
            cache_path=args.output,
            max_pages=args.max_pages,
            overwrite=args.overwrite,
            runtime_meta=runtime_meta,
        )
        print(f"Done: {stats}. Cache saved to {args.output}")
        return 0 if stats["errors"] == 0 else 1
    except ModelLoadError as exc:
        print(f"[FATAL] Model loading failed: {exc}")
        return 1
    finally:
        PatramReader.release_shared_models()
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())

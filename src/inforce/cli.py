"""CLI entry point: `inforce ingest <folder>` and `inforce ask "<question>"`."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from inforce.answer.base import Answerer
from inforce.answer.extractive import ExtractiveBaselineAnswerer
from inforce.answer.patram import CachedPatramAnswerer, PatramAnswerer
from inforce.answer.stepped import SteppedPatramAnswerer
from inforce.clauses import (
    ClauseQueryResult,
    apply_amendments,
    parse_amendment_with_reader,
    parse_base_with_reader,
    query_clause,
)
from inforce.pipeline import DEFAULT_INDEX_PATH, ask_index, ingest_folder
from inforce.readers.base import Reader
from inforce.readers.cached import CachedReader
from inforce.readers.patram import DEFAULT_PATRAM_MODEL, PatramReader
from inforce.readers.tesseract import TesseractReader
from inforce.readers.text_layer import TextLayerReader


def _build_reader(args: argparse.Namespace) -> Reader:
    name = args.reader
    if name in {"patram_markdown", "patram_ocr", "patram_json"}:
        return PatramReader(mode=name.split("_", 1)[1], model_id=args.model_id)
    if name == "tesseract":
        return TesseractReader(lang=args.tesseract_lang, preprocess=True)
    if name == "text_layer":
        return TextLayerReader()
    if name == "cache":
        if not args.cache:
            raise ValueError("--cache <path> is required when --reader cache is selected.")
        return CachedReader(args.cache, reader_name=args.cache_reader)
    raise ValueError(f"Unsupported reader '{name}'.")


def _build_answerer(args: argparse.Namespace) -> Answerer:
    if args.answer_cache is not None:
        return CachedPatramAnswerer(args.answer_cache)
    if args.answerer == "extractive_baseline":
        return ExtractiveBaselineAnswerer()
    return SteppedPatramAnswerer(model=PatramAnswerer(model_id=args.model_id))


def format_ask_output(result: dict[str, object]) -> str:
    """Format an ask_index result into a concise user-facing response."""
    lines = [f"Answer: {result['answer']}"]
    if result["cited_document"]:
        cit = f"[{result['cited_document']}, p. {result['cited_page']}]"
        if result["cited_image"]:
            cit += f" ({result['cited_image']})"
        lines.append(f"Cited: {cit}")
    else:
        lines.append("Cited: none")

    newer = result["newer_documents"]
    if result["replaced_by_newer"] and isinstance(newer, list):
        desc = ", ".join(
            f"{d['circular_no']} ({d['relation']}" + (f", {d['issue_date']}" if d["issue_date"] else "") + ")"
            for d in newer
            if d["relation"] in {"supersedes", "repeals"}
        )
        lines.append(f"Newer replacement: YES — replaced by {desc}")
    elif isinstance(newer, list) and newer:
        desc = ", ".join(
            f"{d['circular_no']} ({d['relation']}" + (f", {d['issue_date']}" if d["issue_date"] else "") + ")"
            for d in newer
        )
        lines.append(f"Newer replacement: No full replacement; amended by {desc}")
    elif result["cited_document"]:
        lines.append("Newer replacement: No (in force; no newer document replaces it)")
    else:
        lines.append("Newer replacement: N/A")

    if result.get("chain_uncertain") and result.get("uncertainty_note"):
        lines.append(f"Warning: {result['uncertainty_note']}")
    if result.get("answerer") == "extractive_cpu_baseline":
        lines.append("Note: Answered by CPU extractive baseline (default for real use is Patram).")
    return "\n".join(lines)


def format_clause_output(result: ClauseQueryResult, *, reader_name: str | None = None) -> str:
    """Format a clause-level as-of query result with reader, status, citations, and text."""
    base_cit = result.base_citation.format() if result.base_citation else "none"
    am_cits = "; ".join(c.format() for c in result.amendment_citations) or "none"
    lines: list[str] = []
    if reader_name:
        lines.append(f"Reader: {reader_name}")
    lines.extend(
        [
            f"Clause: {result.para_id} (as of {result.as_of.isoformat()})",
            f"Status: {result.status}",
            f"Base citation: {base_cit}",
            f"Amendment citation(s): {am_cits}",
        ]
    )
    if result.note:
        lines.append(f"Note: {result.note}")
    for pending in result.pending_changes:
        lines.append(
            f"Pending from {pending.effective_date.isoformat()} [{pending.citation.format()}]: "
            f"{pending.op_type} — {pending.description}"
        )
    lines.append("Text:")
    lines.append(result.text)
    return "\n".join(lines)


def _add_clause_subparser(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_cl = sub.add_parser("clause", help="Query a clause/paragraph as of a date via Patram or cached page reads.")
    p_cl.add_argument("base", type=Path, help="Base regulatory HTML document or folder of page images.")
    p_cl.add_argument("amendments", type=Path, nargs="*", help="Amending HTML document(s) or page-image folder(s).")
    p_cl.add_argument("--para", required=True, help="Paragraph/sub-paragraph/clause/chapter (e.g. 6(1), Chapter-VII).")
    p_cl.add_argument("--as-of", type=str, default=None, help="Point-in-time date YYYY-MM-DD (default: today).")
    p_cl.add_argument(
        "--reader",
        choices=["patram_markdown", "patram_ocr", "patram_json", "tesseract", "cache"],
        default="patram_markdown",
        help="Page reader (default: patram_markdown; never falls back to HTML text).",
    )
    p_cl.add_argument("--model-id", default=DEFAULT_PATRAM_MODEL, help="Local Patram dir or HF model ID.")
    p_cl.add_argument("--tesseract-lang", default="eng", help="Tesseract language code.")
    p_cl.add_argument("--cache", type=Path, default=None, help="Recorded JSON cache when --reader cache.")
    p_cl.add_argument("--cache-reader", default="patram_markdown", help="Reader key inside --cache JSON.")
    p_cl.add_argument("--render-dir", type=Path, default=None, help="Optional directory to keep rendered PNG pages.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inforce",
        description="Ingest PDFs or page images, link document versions, and ask grounded questions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Read a folder of PDFs or page images and build links.")
    p_ing.add_argument("folder", type=Path, help="Folder containing user PDFs or page images.")
    p_ing.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH, help="Output index JSON path.")
    p_ing.add_argument("--reader", choices=["patram_markdown", "patram_ocr", "patram_json", "tesseract", "text_layer", "cache"], default="patram_markdown", help="Page reader (default: patram_markdown).")
    p_ing.add_argument("--model-id", default=DEFAULT_PATRAM_MODEL, help="Local Patram dir or HF model ID.")
    p_ing.add_argument("--tesseract-lang", default="eng", help="Tesseract language code.")
    p_ing.add_argument("--cache", type=Path, default=None, help="Cache JSON when --reader cache.")
    p_ing.add_argument("--cache-reader", default="patram_markdown", help="Reader key in cache JSON.")

    p_ask = sub.add_parser("ask", help="Ask a question against an ingested folder index.")
    p_ask.add_argument("question", type=str, help="Question to answer.")
    p_ask.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH, help="Ingested index JSON path.")
    p_ask.add_argument("--as-of", type=str, default=None, help="Optional YYYY-MM-DD point-in-time date.")
    p_ask.add_argument("--answerer", choices=["patram", "extractive_baseline"], default="patram", help="Answerer backend.")
    p_ask.add_argument("--model-id", default=DEFAULT_PATRAM_MODEL, help="Local Patram dir or HF model ID.")
    p_ask.add_argument("--answer-cache", type=Path, default=None, help="Optional recorded Patram answer cache.")
    p_ask.add_argument("--chunker", choices=["page", "paragraph", "table"], default="page")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--no-filter", action="store_true", help="Include superseded/repealed documents.")
    _add_clause_subparser(sub)
    return parser


def _run_clause_command(args: argparse.Namespace) -> int:
    as_of_d = date.fromisoformat(args.as_of) if args.as_of else date.today()
    reader = _build_reader(args)
    base_tree, reader_label = parse_base_with_reader(args.base, reader, render_dir=args.render_dir)
    amend_docs = [
        parse_amendment_with_reader(p, reader, render_dir=args.render_dir)[0]
        for p in args.amendments
    ]
    applied = apply_amendments(base_tree, amend_docs, as_of=as_of_d)
    result = query_clause(applied, args.para)
    print(format_clause_output(result, reader_name=reader_label))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        reader = _build_reader(args)
        payload = ingest_folder(args.folder, reader=reader, index_path=args.index)
        n_links = sum(len(c["links"]) for c in payload["chain"])
        n_unres = sum(len(c["unresolved_refs"]) for c in payload["chain"])
        print(
            f"Ingested {payload['meta']['num_documents']} docs "
            f"({payload['meta']['num_pages']} pages) with reader={payload['meta']['reader']}; "
            f"links={n_links}, unresolved={n_unres}. Saved index to {args.index}"
        )
        return 0

    if args.command == "ask":
        as_of_d = date.fromisoformat(args.as_of) if args.as_of else None
        result = ask_index(
            question=args.question,
            index_path=args.index,
            answerer=_build_answerer(args),
            as_of=as_of_d,
            chunker_name=args.chunker,
            top_k=args.top_k,
            filter_superseded=not args.no_filter,
        )
        print(format_ask_output(result))
        return 0

    if args.command == "clause":
        return _run_clause_command(args)

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

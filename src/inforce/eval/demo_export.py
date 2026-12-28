"""Static demo bundle exporter for side-by-side stale vs in-force inspection."""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from inforce.answer.base import extract_as_of_date
from inforce.eval.metrics import EvalRow, is_answer_correct, is_stale_answer
from inforce.links.chain import SupersessionChain
from inforce.models import AnswerResult, Citation, Question, RetrievalHit
from inforce.synth.render import render_page_image

_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*|\s*```")
_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*```[a-zA-Z0-9_-]*[ \t]*\r?\n?")

_SCAN_TIER_LABELS = {
    "clean": "clean scan",
    "medium": "medium-quality scan",
    "hard": "poor-quality scan",
}


def clean_page_read(text: str) -> str:
    """Strip markdown code fences from a raw page reading while keeping line breaks."""
    if not text:
        return ""
    cleaned = _FENCE_LINE_RE.sub("", text)
    cleaned = cleaned.replace("```", "")
    return cleaned.strip()


def _clean_text(text: str) -> str:
    """Strip markdown code fences and collapse extra whitespace for clean UI display."""
    cleaned = _FENCE_RE.sub("", text or "").strip()
    return re.sub(r"\s+", " ", cleaned)


def _extract_headline_metrics(rows: list[EvalRow]) -> list[dict[str, Any]]:
    """Extract headline comparison rows (patram_markdown & tesseract, page chunker)."""
    wanted = [
        ("patram_markdown", True, "Patram 1.5 (Markdown) - In-force search"),
        ("patram_markdown", False, "Patram 1.5 (Markdown) - Plain search"),
        ("tesseract", True, "Tesseract OCR - In-force search"),
        ("tesseract", False, "Tesseract OCR - Plain search"),
    ]
    by_key = {
        (r.reader, r.status_filter): r
        for r in rows
        if r.chunker == "page" and not r.quality_gate
    }
    headline: list[dict[str, Any]] = []
    for reader_name, filt, label in wanted:
        row = by_key.get((reader_name, filt))
        if row is None:
            continue
        headline.append(
            {
                "reader": row.reader,
                "chunker": row.chunker,
                "status_filter": row.status_filter,
                "label": label,
                "answer_acc": {
                    "rate": round(row.answer_acc.rate * 100, 1),
                    "ci_low": round(row.answer_acc.ci_low * 100, 1),
                    "ci_high": round(row.answer_acc.ci_high * 100, 1),
                    "successes": row.answer_acc.successes,
                    "total": row.answer_acc.total,
                },
                "stale_rate": {
                    "rate": round(row.stale_rate.rate * 100, 1),
                    "ci_low": round(row.stale_rate.ci_low * 100, 1),
                    "ci_high": round(row.stale_rate.ci_high * 100, 1),
                    "successes": row.stale_rate.successes,
                    "total": row.stale_rate.total,
                },
                "citation_acc": {
                    "rate": round(row.citation_acc.rate * 100, 1),
                    "ci_low": round(row.citation_acc.ci_low * 100, 1),
                    "ci_high": round(row.citation_acc.ci_high * 100, 1),
                    "successes": row.citation_acc.successes,
                    "total": row.citation_acc.total,
                },
                "wrong_rate": {
                    "rate": round(row.answered_wrong_rate.rate * 100, 1),
                    "ci_low": round(row.answered_wrong_rate.ci_low * 100, 1),
                    "ci_high": round(row.answered_wrong_rate.ci_high * 100, 1),
                    "successes": row.answered_wrong_rate.successes,
                    "total": row.answered_wrong_rate.total,
                },
            }
        )
    return headline


def _ensure_page_image(
    citation: Citation | None,
    assets_dir: Path,
    corpus_pages: dict[str, dict[str, Any]],
    corpus_seed: int,
) -> str:
    """Copy cited page image into demo/assets/, rendering it via render_page_image if missing."""
    if citation is None:
        return ""
    src_img = Path(citation.image_path) if citation.image_path else None
    if src_img is not None and src_img.exists() and src_img.is_file():
        dst_img = assets_dir / src_img.name
        if src_img.resolve() != dst_img.resolve():
            shutil.copy2(src_img, dst_img)
        return f"assets/{dst_img.name}"

    page_id = citation.page_id or (src_img.stem if src_img is not None else "")
    page_spec = corpus_pages.get(page_id)
    if page_spec is not None and page_spec.get("markdown"):
        dst_img = assets_dir / f"{page_id}.png"
        render_page_image(
            markdown_text=str(page_spec["markdown"]),
            out_path=dst_img,
            tier=str(page_spec.get("degradation_tier", "clean")),
            seed=corpus_seed * 1000 + abs(hash(page_id)) % 10000,
            page_num=int(page_spec.get("page_num", citation.page_num or 1)),
            total_pages=int(page_spec.get("total_pages", 1)),
        )
        return f"assets/{dst_img.name}"
    return ""


def _build_benchmark_finding(
    rows: list[dict[str, Any]],
    n_questions: int,
    n_docs: int,
    bootstrap_comparisons: list[dict[str, Any]] | None = None,
) -> str:
    """Summarize the public benchmark comparison using bootstrap 95% CIs (lead only when 0 is excluded)."""
    comparisons = bootstrap_comparisons or []
    reader_labels = {
        "tesseract": "Tesseract",
        "docling": "Docling",
        "patram_markdown": "Patram 1.5",
    }

    per_doc_cmps: dict[tuple[str, str], dict[str, Any]] = {}
    for cmp_item in comparisons:
        cfg_a = str(cmp_item.get("config_a", ""))
        cfg_b = str(cmp_item.get("config_b", ""))
        if not cfg_b.startswith("patram_markdown|"):
            continue
        if "|element|per_doc|" not in cfg_b or not cfg_b.endswith("|patram_vlm"):
            continue
        base_reader = cfg_a.split("|", 1)[0]
        metric = str(cmp_item.get("metric", ""))
        if base_reader and metric:
            per_doc_cmps[(base_reader, metric)] = cmp_item

    base_reader = None
    for candidate in ("tesseract", "docling"):
        if (candidate, "recall_at_5") in per_doc_cmps or (candidate, "anls") in per_doc_cmps:
            base_reader = candidate
            break

    if base_reader is None:
        return (
            f"Evaluated {n_questions} questions across {n_docs} documents with the same search "
            f"and same answer writer for all readers."
        )

    base_label = reader_labels.get(base_reader, base_reader)
    parts: list[str] = []

    r5 = per_doc_cmps.get((base_reader, "recall_at_5"))
    if r5 is not None:
        d = float(r5["delta"]) * 100.0
        lo = float(r5["ci_low"]) * 100.0
        hi = float(r5["ci_high"]) * 100.0
        if lo > 0:
            parts.append(
                f"Patram finds more of the needed pages in its top 5 than {base_label}, "
                f"by {d:.1f} points (95% range {lo:.1f} to {hi:.1f})."
            )
        elif hi < 0:
            parts.append(
                f"{base_label} finds more of the needed pages in its top 5 than Patram, "
                f"by {abs(d):.1f} points (95% range {abs(hi):.1f} to {abs(lo):.1f})."
            )
        else:
            parts.append(
                f"The top-5 page-finding gap vs {base_label} ({abs(d):.1f} points) is too small to count."
            )

    anls = per_doc_cmps.get((base_reader, "anls"))
    if anls is not None:
        d = float(anls["delta"]) * 100.0
        lo = float(anls["ci_low"]) * 100.0
        hi = float(anls["ci_high"]) * 100.0
        if lo > 0:
            parts.append(
                f"Patram also leads on answer score by {d:.1f} points "
                f"(95% range {lo:.1f} to {hi:.1f})."
            )
        elif hi < 0:
            parts.append(
                f"{base_label} leads on answer score by {abs(d):.1f} points "
                f"(95% range {abs(hi):.1f} to {abs(lo):.1f})."
            )
        else:
            parts.append(f"The answer-score gap ({abs(d):.1f} points) is too small to count.")

    return " ".join(parts)


def _extract_public_benchmark(benchmark_json_path: Path | None) -> dict[str, Any] | None:
    """Extract MMLongBench-Doc summary (element, per_doc, patram_vlm) from results/mmlongbench.json."""
    if benchmark_json_path is None or not benchmark_json_path.is_file():
        return None
    raw = json.loads(benchmark_json_path.read_text(encoding="utf-8"))
    if raw.get("simulated"):
        return None

    wanted_readers = [
        ("patram_markdown", "Patram 1.5"),
        ("tesseract", "Tesseract"),
        ("docling", "Docling"),
    ]
    by_reader: dict[str, dict[str, Any]] = {}
    for cfg in raw.get("configs") or []:
        if (
            cfg.get("status") == "ok"
            and cfg.get("chunker") == "element"
            and cfg.get("scope") == "per_doc"
            and cfg.get("answerer") == "patram_vlm"
            and isinstance(cfg.get("metrics"), dict)
        ):
            reader_name = str(cfg.get("reader", ""))
            if reader_name and reader_name not in by_reader:
                by_reader[reader_name] = cfg["metrics"]

    rows: list[dict[str, Any]] = []
    for reader_name, label in wanted_readers:
        metrics = by_reader.get(reader_name)
        if metrics is None:
            continue
        rows.append(
            {
                "reader": reader_name,
                "label": label,
                "recall_at_5": round(float(metrics["recall_at_5"]) * 100, 1),
                "citation_correctness": round(float(metrics["citation_correctness"]) * 100, 1),
                "anls": round(float(metrics["anls"]) * 100, 1),
            }
        )

    if not rows:
        return None

    n_questions = int(raw.get("n_examples", 0))
    n_docs = int(raw.get("n_docs", 0))
    bootstrap_comparisons = raw.get("bootstrap_comparisons") or []
    return {
        "benchmark": str(raw.get("benchmark", "mmlongbench")),
        "n_questions": n_questions,
        "n_docs": n_docs,
        "chunker": "element",
        "scope": "per_doc",
        "answerer": "patram_vlm",
        "finding": _build_benchmark_finding(
            rows, n_questions, n_docs, bootstrap_comparisons=bootstrap_comparisons
        ),
        "rows": rows,
    }


def _build_error_note(q: Question, on_res: AnswerResult) -> str:
    """Explain concisely why a known failure example did not match the correct answer."""
    if on_res.is_not_found:
        return (
            f"Missed: retrieved no qualifying match (returned 'not found'); "
            f"correct answer was {q.gold_answer}."
        )
    if on_res.source_circular and q.gold_circular and on_res.source_circular == q.gold_circular:
        scan_desc = _SCAN_TIER_LABELS.get(q.degradation_tier, q.degradation_tier)
        return (
            f"Right circular ({q.gold_circular}), wrong extracted value: got '{on_res.answer}' "
            f"instead of '{q.gold_answer}' (scan noise on {scan_desc})."
        )
    return (
        f"Wrong answer: returned '{on_res.answer}' from {on_res.source_circular or 'unknown'} "
        f"instead of correct answer '{q.gold_answer}' ({q.gold_circular})."
    )


def _select_examples(
    paired: list[
        tuple[
            tuple[Question, list[RetrievalHit], AnswerResult],
            tuple[Question, list[RetrievalHit], AnswerResult],
        ]
    ],
    max_examples: int,
) -> list[
    tuple[
        tuple[Question, list[RetrievalHit], AnswerResult],
        tuple[Question, list[RetrievalHit], AnswerResult],
    ]
]:
    """Select mostly wins (plain stale, in-force right) plus one honest wrong example."""
    if max_examples <= 0 or not paired:
        return []

    wins: list[Any] = []
    wrongs: list[Any] = []
    others: list[Any] = []

    for pair in paired:
        q, _off_hits, off_res = pair[0]
        _, _on_hits, on_res = pair[1]
        on_ok = is_answer_correct(q, on_res)
        off_stale = is_stale_answer(q, off_res)
        if on_ok and off_stale:
            wins.append(pair)
        elif (not on_ok) and q.qtype != "not_found":
            wrongs.append(pair)
        else:
            others.append(pair)

    qtype_rank = {"current": 0, "as_of_date": 1, "what_changed": 2, "not_found": 3, "hindi": 4}
    wins.sort(key=lambda p: (qtype_rank.get(p[0][0].qtype, 9), p[0][0].question_id))
    # Prefer an honest wrong example that still cites a real page image (e.g. OCR typo on hard scan)
    wrongs.sort(
        key=lambda p: (
            0 if (p[1][2].citations and p[1][2].source_circular == p[0][0].gold_circular) else 1,
            0 if p[1][2].citations else 1,
            qtype_rank.get(p[0][0].qtype, 9),
            p[0][0].question_id,
        )
    )

    selected: list[Any] = []
    seen_qids: set[str] = set()
    seen_types: dict[str, int] = defaultdict(int)
    target_good = max(1, max_examples - (1 if wrongs and max_examples >= 2 else 0))

    for pair in wins + others:
        if len(selected) >= target_good:
            break
        q = pair[0][0]
        if q.question_id in seen_qids:
            continue
        if q.qtype == "current" and seen_types[q.qtype] >= 3:
            continue
        if q.qtype != "current" and seen_types[q.qtype] >= 2:
            continue
        selected.append(pair)
        seen_qids.add(q.question_id)
        seen_types[q.qtype] += 1

    if wrongs and len(selected) < max_examples:
        for pair in wrongs:
            if pair[0][0].question_id not in seen_qids:
                selected.append(pair)
                seen_qids.add(pair[0][0].question_id)
                break

    return selected


def export_demo_bundle(
    eval_output: dict[str, Any],
    demo_dir: str | Path,
    max_examples: int = 8,
    benchmark_json_path: str | Path | None = None,
) -> Path:
    """Export side-by-side stale vs in-force examples, headline metrics, and page PNGs for demo/."""
    d_dir = Path(demo_dir)
    assets_dir = d_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    bench_path = (
        Path(benchmark_json_path)
        if benchmark_json_path is not None
        else d_dir.parent / "results" / "mmlongbench.json"
    )

    showcase = eval_output["showcase"]
    on_recs = showcase.get("filter_on") or []
    off_recs = showcase.get("filter_off") or []
    chain: SupersessionChain | None = showcase.get("chain")
    corpus_pages: dict[str, dict[str, Any]] = showcase.get("corpus_pages") or {}
    corpus_seed = int(showcase.get("corpus_seed", 42))
    cache_store = showcase.get("cache_store")

    paired = list(zip(off_recs, on_recs))
    chosen = _select_examples(paired, max_examples=max_examples)

    examples: list[dict[str, Any]] = []
    for (q, _off_hits, off_res), (_, _on_hits, on_res) in chosen:
        primary_cit = on_res.citations[0] if on_res.citations else (off_res.citations[0] if off_res.citations else None)
        img_rel = _ensure_page_image(primary_cit, assets_dir, corpus_pages, corpus_seed)

        page_id = primary_cit.page_id if primary_cit else ""
        patram_read = ""
        tesseract_read = ""
        if cache_store is not None and page_id:
            patram_pt = cache_store.get("patram_markdown", page_id)
            tess_pt = cache_store.get("tesseract", page_id)
            if patram_pt is not None:
                patram_read = clean_page_read(patram_pt.text)
            if tess_pt is not None:
                tesseract_read = clean_page_read(tess_pt.text)

        lineage: list[dict[str, str]] = []
        anchor_cno = on_res.source_circular or off_res.source_circular
        if chain and anchor_cno and anchor_cno in chain.circulars:
            as_of_d = extract_as_of_date(q.question)
            for cno in chain.chain_for(anchor_cno):
                meta = chain.circulars[cno]
                lineage.append(
                    {
                        "circular_no": cno,
                        "issue_date": meta.issue_date.isoformat() if meta.issue_date else "",
                        "status": chain.status(cno, as_of=as_of_d),
                    }
                )

        off_ok = is_answer_correct(q, off_res)
        on_ok = is_answer_correct(q, on_res)
        examples.append(
            {
                "question_id": q.question_id,
                "question": q.question,
                "qtype": q.qtype,
                "as_of": q.as_of,
                "gold_answer": q.gold_answer,
                "degradation_tier": q.degradation_tier,
                "plain_search": {
                    "answer": _clean_text(off_res.answer),
                    "citation": off_res.format_citations(),
                    "status": off_res.source_status or "not_found",
                    "is_stale": is_stale_answer(q, off_res),
                    "is_correct": off_ok,
                    "evidence": _clean_text(off_res.evidence),
                },
                "inforce_system": {
                    "answer": _clean_text(on_res.answer),
                    "citation": on_res.format_citations(),
                    "status": on_res.source_status or "not_found",
                    "is_correct": on_ok,
                    "is_wrong": not on_ok,
                    "error_note": "" if on_ok else _build_error_note(q, on_res),
                    "replaced_value": _clean_text(on_res.replaced_value) if on_res.replaced_value else None,
                    "replaced_citation": (
                        on_res.replaced_citation.format() if on_res.replaced_citation else None
                    ),
                    "evidence": _clean_text(on_res.evidence),
                    "image": img_rel,
                },
                "page_reads": {
                    "patram": patram_read,
                    "tesseract": tesseract_read,
                },
                "chain": lineage,
            }
        )

    payload = {
        "meta": eval_output["meta"],
        "reader": showcase["reader"],
        "chunker": showcase["chunker"],
        "headline_metrics": _extract_headline_metrics(eval_output.get("rows") or []),
        "public_benchmark": _extract_public_benchmark(bench_path),
        "examples": examples,
    }
    js_path = d_dir / "data.js"
    js_path.write_text(
        "window.INFORCE_DEMO_DATA = " + json.dumps(payload, indent=2, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return js_path

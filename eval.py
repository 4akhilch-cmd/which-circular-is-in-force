"""Run the inforce evaluation matrix (reader x chunker x filter x quality gate) on CPU."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from inforce.benchmarks.runs import evaluate_benchmark_runs_file, format_runs_report_markdown
from inforce.eval.runner import export_demo_bundle, format_markdown_table, run_eval_matrix
from inforce.readers.simulated import build_simulated_demo_cache
from inforce.synth.generator import generate_synthetic_corpus

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_BENCHMARK_RUNS = REPO_ROOT / "cache" / "mmlongbench_runs.json"


def _ensure_demo_assets(corpus_dir: Path, cache_path: Path, seed: int) -> None:
    """Generate the synthetic corpus and clearly labelled simulated demo cache if needed."""
    corpus_json = corpus_dir / "corpus.json"
    if not corpus_json.exists():
        print(f"Generating deterministic synthetic corpus (seed={seed}) in {corpus_dir} ...")
        corpus = generate_synthetic_corpus(corpus_dir, seed=seed, render_images=True)
    else:
        corpus = json.loads(corpus_json.read_text(encoding="utf-8"))

    if not cache_path.exists():
        print(f"Building clearly labelled SIMULATED demo cache at {cache_path} ...")
        store = build_simulated_demo_cache(corpus["pages"], seed=seed)
        store.save(cache_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate synthetic circular matrix and/or public MMLongBench-Doc runs on CPU."
    )
    parser.add_argument(
        "--demo-cache",
        action="store_true",
        help="Generate/use deterministic synthetic corpus and clearly labelled simulated demo cache.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=REPO_ROOT / "synth_corpus",
        help="Path to corpus directory containing corpus.json and questions.json.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Path to recorded reader JSON cache (default: cache/recorded_cache.json, or cache/demo_cache.json with --demo-cache).",
    )
    parser.add_argument(
        "--answer-cache",
        type=Path,
        default=None,
        help="Optional separate JSON cache containing recorded PatramAnswerer outputs.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=None,
        help="Path to exported public benchmark runs JSON (e.g. cache/mmlongbench_runs.json).",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=1000,
        help="Number of document-clustered bootstrap resamples for --benchmark (default: 1000).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory where JSON and Markdown evaluation tables are written.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for synthetic corpus and bootstrap CIs.")
    parser.add_argument("--top-k", type=int, default=5, help="k for Retrieval Recall@k.")
    parser.add_argument(
        "--chunkers",
        nargs="+",
        default=["page", "paragraph", "table"],
        help="Chunkers to evaluate (page, paragraph, table).",
    )
    parser.add_argument(
        "--quality-gates",
        nargs="+",
        choices=["off", "on"],
        default=["off", "on"],
        help="Quality gate modes to evaluate (default: off on).",
    )
    parser.add_argument(
        "--no-demo-export",
        action="store_true",
        help="Skip updating demo/data.js and demo/assets/.",
    )
    return parser.parse_args(argv)


def _run_synthetic_eval(args: argparse.Namespace) -> None:
    corpus_dir: Path = args.corpus
    cache_path: Path = (
        args.cache
        if args.cache is not None
        else (REPO_ROOT / "cache" / ("demo_cache.json" if args.demo_cache else "recorded_cache.json"))
    )

    if args.demo_cache:
        _ensure_demo_assets(corpus_dir, cache_path, seed=args.seed)

    gates = tuple(g == "on" for g in args.quality_gates)
    output = run_eval_matrix(
        corpus_dir=corpus_dir,
        cache_path=cache_path,
        chunkers=tuple(args.chunkers),
        top_k=args.top_k,
        quality_gates=gates,
        answer_cache_path=args.answer_cache,
    )
    table_md = format_markdown_table(output["rows"])

    if output["meta"].get("simulated_cache"):
        print("\n[NOTE] Running on SIMULATED DEMO CACHE (not real GPU Patram/Tesseract reads).")
        print("       Record real GPU outputs with `python scripts/record_gpu.py` before reporting scores.\n")

    print(table_md)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "eval_demo" if args.demo_cache else "eval_results"
    md_path = args.out_dir / f"{stem}.md"
    json_path = args.out_dir / f"{stem}.json"

    banner = (
        "# Evaluation Results (SIMULATED DEMO CACHE — NOT REAL GPU READS)\n\n"
        if output["meta"].get("simulated_cache")
        else "# Evaluation Results\n\n"
    )
    md_path.write_text(banner + table_md + "\n", encoding="utf-8")

    serializable = {
        "meta": output["meta"],
        "rows": [r.to_dict() for r in output["rows"]],
    }
    json_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {md_path} and {json_path}")

    if not args.no_demo_export:
        if output["meta"].get("simulated_cache"):
            print(
                "Skipped updating demo/data.js for simulated cache "
                "(run `python eval.py --cache cache/recorded_cache.json` to update demo from real reads)."
            )
        else:
            js_path = export_demo_bundle(
                output,
                REPO_ROOT / "demo",
                benchmark_json_path=args.out_dir / "mmlongbench.json",
            )
            print(f"Updated static demo data at {js_path}")


def _run_public_benchmark_eval(runs_path: Path, args: argparse.Namespace) -> None:
    payload, md_path, json_path = evaluate_benchmark_runs_file(
        runs_path=runs_path,
        out_dir=args.out_dir,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    print("\n" + format_runs_report_markdown(payload))
    print(f"Wrote {md_path} and {json_path}")


def _summary_lines(out_dir: Path, *, include_ours: bool) -> list[str]:
    """Short plain-text recap of both tables, read back from the files just written."""
    lines: list[str] = []
    ours = out_dir / "eval_results.json"
    if include_ours and ours.is_file():
        rows = json.loads(ours.read_text(encoding="utf-8"))["rows"]
        picked = {(r["reader"], r["status_filter"]): r for r in rows if r["chunker"] == "page" and not r["quality_gate"]}
        lines += ["OUR TEST (120 questions, 40 fictional circulars)", f"  {'Reader and search':<30}{'Correct':>9}{'Outdated':>11}"]
        for reader, name in (("patram_markdown", "Patram 1.5"), ("tesseract", "Tesseract")):
            for on, search in ((True, "in force only"), (False, "plain search")):
                row = picked.get((reader, on))
                if row:
                    label = f"{name}, {search}"
                    lines.append(f"  {label:<30}{row['answer_acc']['rate']:>9.1%}{row['stale_rate']['rate']:>11.1%}")
    unseen = out_dir / "unseen.json"
    if include_ours and unseen.is_file():
        lines += ["", "SECOND TEST (100 new questions, scored once with the code frozen)", '  "+ writer" = Patram also writes the answer', f"  {'Reader and search':<34}{'Correct':>9}{'Outdated':>11}"]
        for reader, rows in json.loads(unseen.read_text(encoding="utf-8")).items():
            for key, search in (("In-force filter (ours)", "in force only"), ("Plain search", "plain search")):
                if key in rows:
                    row = rows[key]
                    label = f"{reader.replace(', Patram writes the answer', ' + writer')}, {search}"
                    lines.append(f"  {label:<34}{row['correct_pct']:>8.1f}%{row['outdated_pct']:>10.1f}%")
    lines += _third_test_lines(out_dir) if include_ours else []
    public = out_dir / "mmlongbench.json"
    if public.is_file():
        data = json.loads(public.read_text(encoding="utf-8"))
        lines += ["", f"PUBLIC BENCHMARK (MMLongBench-Doc, {data['n_examples']} questions, {data['n_docs']} documents)"]
        lines.append(f"  {'Pages read by':<30}{'Top 5':>9}{'Citation':>11}{'ANLS':>8}")
        names = {"patram_markdown": "Patram 1.5", "tesseract": "Tesseract", "docling": "Docling"}
        for cfg in data["configs"]:
            if cfg["scope"] == "per_doc" and cfg["answerer"] in ("patram_vlm", "patram_steps") and cfg.get("metrics"):
                m = cfg["metrics"]
                name = names.get(cfg["reader"], cfg["reader"]) + (", small steps" if cfg["answerer"] == "patram_steps" else "")
                lines.append(f"  {name:<30}{m['recall_at_5']:>9.1%}{m['citation_correctness']:>11.1%}{m['anls']:>8.1%}")
    chunking = out_dir / "chunking.json"
    if chunking.is_file():
        means = json.loads(chunking.read_text(encoding="utf-8"))["means"]
        lines += ["", "HOW TO SPLIT PAGES (MMLongBench-Doc, 27 documents together, needed pages in the best 5 pieces)"]
        lines.append(f"  {'Split by':<30}{'Patram':>9}{'Tesseract':>11}{'Docling':>9}")
        for key, name in (("page", "Whole page"), ("element", "Tables kept, headers repeated"), ("paragraph", "Paragraphs"), ("fixed", "Fixed 600 characters")):
            row = [means[f"{reader}|{key}|pooled"]["pieces5"] for reader in ("patram_markdown", "tesseract", "docling")]
            lines.append(f"  {name:<30}{row[0]:>8}%{row[1]:>10}%{row[2]:>8}%")
    rbi = out_dir / "rbi_scans.json"
    if include_ours and rbi.is_file():
        lines += ["", "REAL RBI AMENDMENTS (78 changed paragraphs, read from scans)"]
        lines.append(f"  {'Pages read by':<30}{'Right':>9}{'Flagged':>11}{'Wrong':>8}")
        for name, data in json.loads(rbi.read_text(encoding="utf-8")).items():
            totals = [sum(row[key] for row in data["documents"].values()) for key in ("correct", "flagged", "wrong")]
            lines.append(f"  {name:<30}{totals[0]:>9}{totals[1]:>11}{totals[2]:>8}")
    return lines


def _third_test_lines(out_dir: Path) -> list[str]:
    """Summarise the test written for the improved answer step."""
    path = out_dir / "third.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    lines = ["", "THIRD TEST (80 new questions, scored once with the improved answer step frozen)", f"  {'Reader and search':<46}{'Correct':>9}{'Outdated':>11}"]
    for reader, rows in data["readers"].items():
        for key, search in (("In-force filter (ours)", "in force only"), ("Plain search", "plain search")):
            label = f"{reader.replace('Patram 1.5, ', '')}, {search}"
            lines.append(f"  {label:<46}{rows[key]['correct_pct']:>8.1f}%{rows[key]['outdated_pct']:>10.1f}%")
    if first := data.get("first_test_small_steps"):
        label = "Same small steps on the FIRST test (seen before)"
        lines.append(f"  {label:<46}{first['correct_pct']:>7.1f}%{first['outdated_pct']:>10.1f}%")
    lines += ["", "WHICH FORM SHOULD PATRAM RETURN? (third test, same rules write every answer)"]
    lines += [f"  {name:<46}{row['correct_pct']:>8.1f}%{row['outdated_pct']:>10.1f}%" for name, row in data["formats"].items()]
    return lines


def _run_extra_scores() -> None:
    """Run each extra scorer whose saved inputs are present."""
    extras = (
        (REPO_ROOT / "cache" / "rbi_scan_cache.json", "score_rbi_scans.py"),
        (REPO_ROOT / "synth_corpus" / "hindi_questions.json", "score_hindi.py"),
        (REPO_ROOT / "cache" / "recorded_cache.json", "score_newest.py"),
        (REPO_ROOT / "cache" / "unseen_cache.json", "score_unseen.py"),
        (REPO_ROOT / "cache" / "third_cache.json", "score_third.py"),
        (REPO_ROOT / "cache" / "chunking_runs.json", "score_chunking.py"),
    )
    jobs = [
        subprocess.Popen([sys.executable, str(REPO_ROOT / "scripts" / script)], stdout=subprocess.PIPE, encoding="utf-8")
        for needed, script in extras
        if needed.is_file()
    ]
    for job in jobs:
        print(job.communicate()[0], flush=True)
        if job.returncode:
            raise SystemExit(f"{job.args[1]} failed")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_synthetic = (args.benchmark is None) or (args.cache is not None) or args.demo_cache

    if args.benchmark is not None:
        if not args.benchmark.is_file():
            raise FileNotFoundError(f"Benchmark runs file not found: {args.benchmark}")
        _run_public_benchmark_eval(args.benchmark, args)
    elif not args.demo_cache and args.cache is None:
        if DEFAULT_BENCHMARK_RUNS.is_file():
            _run_public_benchmark_eval(DEFAULT_BENCHMARK_RUNS, args)
        else:
            print(
                f"\n[SKIP] Public benchmark runs file not found at {DEFAULT_BENCHMARK_RUNS}; "
                "skipping MMLongBench-Doc evaluation."
            )
        _run_extra_scores()

    # Last, because the demo file it writes also shows the benchmark scores.
    if run_synthetic:
        _run_synthetic_eval(args)

    if not args.demo_cache:
        print("\n" + "=" * 62 + "\n" + "\n".join(_summary_lines(args.out_dir, include_ours=run_synthetic)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

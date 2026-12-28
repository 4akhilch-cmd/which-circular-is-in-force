"""Create a clean, judge-ready public copy of this repository under `dist_public/`.

Copies ONLY the strict allow-list:
- src/
- tests/
- scripts/
- eval.py
- pyproject.toml
- README.md
- DATA_LICENSES.md
- LICENSE
- docs/WRITEUP.md, docs/WRITEUP.pdf, docs/demo.png
- api/ask.py
- demo/
- synth_corpus/
- cache/recorded_cache.json
- cache/mmlongbench_runs.json and cache/chunking_runs.json (when present; audited to contain no "text" or "question" field)
- results/
- probe/kaggle/try_your_own.ipynb -> notebooks/try_your_own.ipynb

Never copies `data/`, `probe/` (except the public notebook above), `briefs/`, `.venv/`, raw RBI web pages, or any token.
The only RBI images copied are the few demo pages in demo/assets/rbi, made from RBI's unaltered words.
Runs a post-copy audit over `dist_public/` and fails loudly if anything forbidden is found.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWLIST_DIRS: tuple[str, ...] = (
    "src",
    "tests",
    "scripts",
    "demo",
    "synth_corpus",
    "unseen_corpus",
    "third_corpus",
    "results",
)

ALLOWLIST_FILES: tuple[str, ...] = (
    "eval.py",
    "pyproject.toml",
    "README.md",
    "DATA_LICENSES.md",
    "LICENSE",
    "docs/WRITEUP.md",
    "cache/recorded_cache.json",
)

OPTIONAL_ALLOWLIST_FILES: tuple[str, ...] = (
    "docs/WRITEUP.pdf",
    "docs/demo.png",
    "api/ask.py",
    "cache/mmlongbench_runs.json",
    "cache/chunking_runs.json",
    "cache/rbi_scan_cache.json",
    "cache/rbi_expected.json",
    "cache/unseen_cache.json",
    "cache/third_cache.json",
)

_BENCHMARK_RUNS_FORBIDDEN_KEYS: frozenset[str] = frozenset({"text", "question"})

RENAMED_ALLOWLIST_FILES: tuple[tuple[str, str], ...] = (
    ("probe/kaggle/try_your_own.ipynb", "notebooks/try_your_own.ipynb"),
)

FORBIDDEN_TOP_LEVEL: frozenset[str] = frozenset({
    "data",
    "probe",
    "briefs",
    ".venv",
    "venv",
    ".git",
    ".pytest_cache",
})

_IGNORE_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache"})
_IGNORE_FILE_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".pyd")
_FORBIDDEN_FILENAME_RE = re.compile(
    r"^(?:rbi_\d+|md_\d+)\.(?:html|htm|png|jpg|jpeg|webp|pdf)$|^kaggle\.json$|^\.env(?:\..+)?$",
    re.IGNORECASE,
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b|"
    r"\bsk-[A-Za-z0-9]{20,}\b|\bAIza[0-9A-Za-z_-]{35}\b)"
)
_TEXT_AUDIT_EXTS: frozenset[str] = frozenset({
    ".py", ".md", ".txt", ".json", ".ipynb", ".js", ".html", ".htm", ".toml", ".yml", ".yaml", ".cfg", ".ini",
})


def _ignore_copy(_src: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in _IGNORE_DIR_NAMES or name.endswith(".egg-info") or name.endswith(_IGNORE_FILE_SUFFIXES):
            ignored.add(name)
    return ignored


def _find_forbidden_json_keys(obj: Any, forbidden: frozenset[str], prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}" if prefix else key_str
            if key_str.lower() in forbidden:
                hits.append(path)
            hits.extend(_find_forbidden_json_keys(v, forbidden, prefix=path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_forbidden_json_keys(item, forbidden, prefix=f"{prefix}[{idx}]"))
    return hits


def audit_public_copy(dest_dir: Path) -> list[str]:
    """Verify `dest_dir` contains no forbidden folders, RBI page artifacts, or secret tokens."""
    violations: list[str] = []

    for child in dest_dir.iterdir():
        if child.name in FORBIDDEN_TOP_LEVEL:
            violations.append(f"Forbidden top-level entry present: {child.name}")

    for path in sorted(dest_dir.rglob("*")):
        rel = path.relative_to(dest_dir).as_posix()
        if path.is_dir():
            if path.name in _IGNORE_DIR_NAMES or path.name.endswith(".egg-info"):
                violations.append(f"Build/cache directory leaked: {rel}")
            continue

        if _FORBIDDEN_FILENAME_RE.match(path.name):
            violations.append(f"Forbidden RBI or credential file present: {rel}")
            continue

        if path.suffix.lower() in _TEXT_AUDIT_EXTS or path.name == "LICENSE":
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError as exc:
                violations.append(f"Unreadable file during audit: {rel} ({exc})")
                continue
            if _SECRET_TOKEN_RE.search(content):
                violations.append(f"Potential secret token found in: {rel}")
            if path.suffix.lower() in {".html", ".htm"} and (
                "NotificationUser" in content or "BS_ViewMasDirections" in content
            ):
                violations.append(f"RBI HTML page content found in: {rel}")

    for name in ("mmlongbench_runs.json", "chunking_runs.json"):
        runs_file = dest_dir / "cache" / name
        if not runs_file.is_file():
            continue
        try:
            runs_data = json.loads(runs_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            violations.append(f"Invalid JSON in cache/{name}: {exc}")
            continue
        bad_keys = _find_forbidden_json_keys(runs_data, _BENCHMARK_RUNS_FORBIDDEN_KEYS)
        if bad_keys:
            sample = ", ".join(bad_keys[:5])
            violations.append(f"Forbidden dataset text/question field(s) found in cache/{name}: {sample}")

    return violations


def make_public_copy(source_root: Path = REPO_ROOT, dest_dir: Path | None = None) -> dict[str, int]:
    """Build a clean public copy at `dest_dir` (default: `<source_root>/dist_public`)."""
    src = Path(source_root).resolve()
    dst = Path(dest_dir).resolve() if dest_dir is not None else (src / "dist_public")

    if dst == src or dst in src.parents:
        raise ValueError(f"Unsafe destination directory: {dst}")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    missing: list[str] = []
    for rel_dir in ALLOWLIST_DIRS:
        if not (src / rel_dir).is_dir():
            missing.append(rel_dir)
    for rel_file in ALLOWLIST_FILES:
        if not (src / rel_file).is_file():
            missing.append(rel_file)
    for src_rel, _dst_rel in RENAMED_ALLOWLIST_FILES:
        if not (src / src_rel).is_file():
            missing.append(src_rel)
    if missing:
        raise FileNotFoundError(f"Required public-copy item(s) missing from {src}: {', '.join(missing)}")

    for rel_dir in ALLOWLIST_DIRS:
        shutil.copytree(src / rel_dir, dst / rel_dir, ignore=_ignore_copy)

    for rel_file in ALLOWLIST_FILES:
        target = dst / rel_file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel_file, target)

    for rel_file in OPTIONAL_ALLOWLIST_FILES:
        src_file = src / rel_file
        if src_file.is_file():
            target = dst / rel_file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, target)

    for src_rel, dst_rel in RENAMED_ALLOWLIST_FILES:
        target = dst / dst_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / src_rel, target)

    violations = audit_public_copy(dst)
    if violations:
        shutil.rmtree(dst)
        joined = "\n  - ".join(violations)
        raise RuntimeError(f"Public copy audit failed; removed {dst}:\n  - {joined}")

    files_copied = sum(1 for p in dst.rglob("*") if p.is_file())
    dirs_copied = sum(1 for p in dst.rglob("*") if p.is_dir())
    return {"files": files_copied, "dirs": dirs_copied}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a clean public copy under dist_public/.")
    parser.add_argument("--source", type=Path, default=REPO_ROOT, help="Source workspace root.")
    parser.add_argument("--dest", type=Path, default=None, help="Output directory (default: <source>/dist_public).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dest = args.dest if args.dest is not None else (args.source / "dist_public")
    stats = make_public_copy(source_root=args.source, dest_dir=dest)
    print(f"Created clean public copy at {dest} ({stats['files']} files, {stats['dirs']} dirs; audit passed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

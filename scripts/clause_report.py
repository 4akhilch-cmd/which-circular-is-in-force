"""Report clause-amendment parsing and application coverage across base/amendment pairs."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from inforce.clauses import apply_amendments, parse_amendment_html, parse_base_html
from inforce.loaders.rbi import extract_rbi_notification

_IND_LEAD_RE = re.compile(r"(?:specified\s+below|following\s+manner|as\s+under|as\s+follows)", re.IGNORECASE)
_IND_MARKER_RE = re.compile(r"^(?:\(\d+\)|\(\s*[ivxlcdm]+\s*\)|\d+\.)\s+(.+)$", re.IGNORECASE)
_IND_ALPHA_RE = re.compile(r"^\([a-z]\)\s+(.+)$")
_IND_ACTION_RE = re.compile(
    r"(?:said\s+directions|master\s+direction|principal\s+directions|"
    r"shall\s+be\s+(?:deleted|omitted|inserted|substituted|replaced|renamed|added|amended|modified))",
    re.IGNORECASE,
)
_IND_SIGNATORY_RE = re.compile(
    r"^\([A-Z][A-Za-z.\s]+\)\s*(?:\n\s*)?"
    r"(?:Chief General Manager|Executive Director|General Manager|Deputy Governor|Governor)",
)


@dataclass(frozen=True)
class PairReport:
    """Coverage report for one (amendment, base) HTML pair."""

    amendment_file: str
    base_file: str | None
    effective_date: date | None
    independent_items: int
    ops_found: int
    applied: int
    unapplied: int
    unapplied_details: tuple[tuple[int, str, str, str], ...]
    error: str | None = None

    @property
    def missed(self) -> int:
        return max(0, self.independent_items - self.ops_found)


def count_amendment_list_items_independent(html_path: str | Path) -> int:
    """Count top-level amendment list items independently of amendment_parser."""
    notif = extract_rbi_notification(html_path)
    texts = [t.strip() for _, t in notif.blocks if t.strip()]
    start = 0
    for idx, txt in enumerate(texts[:25]):
        if _IND_LEAD_RE.search(txt):
            start = idx + 1
            break

    count = 0
    in_scope_block = False
    for txt in texts[start:]:
        if count > 0 and _IND_SIGNATORY_RE.match(txt):
            break
        m_top = _IND_MARKER_RE.match(txt)
        if m_top and _IND_ACTION_RE.search(m_top.group(1)):
            body = m_top.group(1).strip()
            if body.endswith((":", "-", "\u2013", "\u2014")) and "namely" not in body.lower():
                in_scope_block = True
            else:
                in_scope_block = False
                count += 1
            continue
        if in_scope_block:
            m_sub = _IND_ALPHA_RE.match(txt)
            if m_sub and _IND_ACTION_RE.search(m_sub.group(1)):
                count += 1
    return count


def _resolve_base_path(probe_dir: Path, base_id: str | None) -> Path | None:
    if not base_id:
        return None
    for cand in (probe_dir / "base" / f"md_{base_id}.html", probe_dir / f"md_{base_id}.html"):
        if cand.exists():
            return cand
    return None


def evaluate_pair(amend_path: Path, probe_dir: Path, as_of: date | None = None) -> PairReport:
    """Parse and apply one amendment HTML against its linked base Master Direction."""
    ind_count = count_amendment_list_items_independent(amend_path)
    amend = parse_amendment_html(amend_path)
    base_path = _resolve_base_path(probe_dir, amend.base_id)
    if base_path is None:
        return PairReport(
            amendment_file=amend_path.name,
            base_file=None,
            effective_date=amend.effective_date,
            independent_items=ind_count,
            ops_found=len(amend.operations),
            applied=0,
            unapplied=len(amend.operations),
            unapplied_details=(),
            error=f"base document for id={amend.base_id!r} not found",
        )

    base_tree = parse_base_html(base_path)
    eval_date = as_of or amend.effective_date or date.today()
    applied_doc = apply_amendments(base_tree, [amend], as_of=eval_date)
    details = tuple(
        (u.op.index, u.op.op_type, u.op.target or "(none)", u.reason)
        for u in applied_doc.unapplied_ops
    )
    return PairReport(
        amendment_file=amend_path.name,
        base_file=base_path.name,
        effective_date=amend.effective_date,
        independent_items=ind_count,
        ops_found=len(amend.operations),
        applied=len(applied_doc.applied_ops),
        unapplied=len(applied_doc.unapplied_ops),
        unapplied_details=details,
    )


def discover_amendments(probe_dir: Path, only_files: list[str] | None = None) -> list[Path]:
    """Return sorted amendment HTML files in probe_dir (filtered if only_files is given)."""
    if only_files:
        return [probe_dir / name for name in only_files]
    rbi_files = sorted(probe_dir.glob("rbi_*.html"))
    if rbi_files:
        return rbi_files
    return sorted(p for p in probe_dir.glob("*.html") if not p.name.startswith("md_"))


def format_report(reports: list[PairReport]) -> str:
    """Format per-pair clause amendment coverage and unapplied reasons."""
    lines = [
        "Amendment | Base | Effective | IndepItems | OpsFound | Missed | Applied | Unapplied",
        "--- | --- | --- | ---: | ---: | ---: | ---: | ---:",
    ]
    for rep in reports:
        eff = rep.effective_date.isoformat() if rep.effective_date else "missing"
        lines.append(
            f"{rep.amendment_file} | {rep.base_file or 'MISSING'} | {eff} | "
            f"{rep.independent_items} | {rep.ops_found} | {rep.missed} | "
            f"{rep.applied} | {rep.unapplied}"
        )
    tot_ind = sum(r.independent_items for r in reports)
    tot_ops = sum(r.ops_found for r in reports)
    tot_miss = sum(r.missed for r in reports)
    tot_app = sum(r.applied for r in reports)
    tot_un = sum(r.unapplied for r in reports)
    lines.append(f"TOTAL | {len(reports)} pairs | - | {tot_ind} | {tot_ops} | {tot_miss} | {tot_app} | {tot_un}")

    for rep in reports:
        if rep.error:
            lines.append(f"\n[{rep.amendment_file}] ERROR: {rep.error}")
        if rep.unapplied_details:
            lines.append(f"\n[{rep.amendment_file} -> {rep.base_file}] Unapplied ({rep.unapplied}):")
            for idx, op_type, tgt, reason in rep.unapplied_details:
                lines.append(f"  - op {idx} ({op_type}, target={tgt}): {reason}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clause amendment coverage report per base/amendment pair.")
    parser.add_argument("probe_dir", type=Path, help="Directory with amendment HTML files and base/md_<id>.html.")
    parser.add_argument("--as-of", type=str, default=None, help="Optional YYYY-MM-DD query date.")
    parser.add_argument("--files", nargs="*", default=None, help="Optional subset of amendment filenames.")
    args = parser.parse_args(argv)
    as_of_d = date.fromisoformat(args.as_of) if args.as_of else None
    files = discover_amendments(args.probe_dir, only_files=args.files)
    reports = [evaluate_pair(path, args.probe_dir, as_of=as_of_d) for path in files]
    print(format_report(reports))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

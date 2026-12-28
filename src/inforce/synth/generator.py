"""Deterministic generator for the synthetic MFCA regulatory circular corpus."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from inforce.synth.questions import build_questions
from inforce.synth.render import render_page_image
from inforce.synth.templates import CHAIN_SPECS, ChainSpec, VersionSpec

DEGRADATION_TIERS = ("clean", "medium", "hard")


def _format_table(chain: ChainSpec, v: VersionSpec) -> str:
    vals = (v.tier1_value, v.tier2_value, v.tier3_value)
    lines = [
        f"## {chain.table_title}",
        f"| {chain.tier_col} | {chain.threshold_col} | {chain.value_col} |",
        "| --- | --- | --- |",
    ]
    for (tier_name, threshold), val in zip(chain.tier_rows, vals):
        lines.append(f"| {tier_name} | {threshold} | {val} |")
    return "\n".join(lines)


def _build_circular_pages(
    chain: ChainSpec,
    version: VersionSpec,
    prev_version: VersionSpec | None,
) -> list[str]:
    """Generate clean Markdown text for 1-page or 2-page circular documents."""
    if prev_version is None:
        rel_line = "Status: Master circular issued under MFCA Regulatory Framework."
    elif version.relation == "amends":
        rel_line = (
            f"Supersession / Modification: Amends {prev_version.circular_no} "
            f"dated {prev_version.issue_date} with updated thresholds below."
        )
    else:
        rel_line = (
            f"Supersession / Modification: Issued in supersession of "
            f"{prev_version.circular_no} dated {prev_version.issue_date}."
        )

    header = [
        "# MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC",
        f"Circular No.: {version.circular_no}",
        f"Effective Date: {version.issue_date}",
        f"Subject: {chain.subject}",
        rel_line,
        "",
        "## 1. Core Regulatory Mandate",
        f"All regulated entities shall comply with the {chain.primary_label}: {version.primary_value}.",
        f"Additionally, entities must maintain the {chain.secondary_label}: {version.secondary_value}.",
    ]

    if not version.multi_page:
        header.extend(
            [
                "",
                _format_table(chain, version),
                "",
                "Compliance officers must log internal adherence within 30 calendar days.",
            ]
        )
        return ["\n".join(header)]

    page1 = "\n".join(
        header
        + [
            "",
            "## 2. Transition and Supervisory Review",
            (
                f"This directive updates prior supervisory benchmarks for {chain.subject.lower()}. "
                "Regulated entities must reconcile internal policy manuals, board risk dashboards, "
                "and quarterly statutory attestation packs prior to the next supervisory inspection cycle."
            ),
            (
                "Auditors shall verify documentary evidence of compliance across branches, "
                "digital channels, and third-party service partners as detailed on Page 2."
            ),
        ]
    )

    page2 = "\n".join(
        [
            f"# {chain.subject} (Continued — SYNTHETIC)",
            f"Circular No.: {version.circular_no}",
            f"Effective Date: {version.issue_date}",
            "",
            _format_table(chain, version),
            "",
            "## 3. Reporting and Governance Annex",
            (
                "Quarterly returns referencing the schedule above shall be signed by the Chief "
                "Compliance Officer and archived for five years for synthetic benchmark verification."
            ),
        ]
    )
    return [page1, page2]


def generate_synthetic_corpus(
    output_dir: str | Path,
    seed: int = 42,
    render_images: bool = True,
) -> dict[str, Any]:
    """Generate the deterministic synthetic corpus (~40 circulars, 12 chains, 120 questions)."""
    out_root = Path(output_dir)
    pages_dir = out_root / "pages"
    out_root.mkdir(parents=True, exist_ok=True)
    if render_images:
        pages_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    circular_entries: list[dict[str, Any]] = []
    page_entries: list[dict[str, Any]] = []
    tier_by_circular: dict[str, str] = {}

    for chain_idx, chain in enumerate(CHAIN_SPECS):
        for v_idx, version in enumerate(chain.versions):
            # Deterministic spread across clean / medium / hard
            tier = DEGRADATION_TIERS[(chain_idx + v_idx + rng.randint(0, 2)) % 3]
            tier_by_circular[version.circular_no] = tier
            prev = chain.versions[v_idx - 1] if v_idx > 0 else None
            page_texts = _build_circular_pages(chain, version, prev)

            safe_cno = version.circular_no.replace("/", "_")
            c_page_ids: list[str] = []
            for p_num, md_text in enumerate(page_texts, start=1):
                page_id = f"{safe_cno}_p{p_num}"
                img_rel = f"pages/{page_id}.png"
                img_abs = out_root / img_rel
                if render_images:
                    page_seed = seed * 1000 + len(page_entries) + 1
                    render_page_image(
                        markdown_text=md_text,
                        out_path=img_abs,
                        tier=tier,
                        seed=page_seed,
                        page_num=p_num,
                        total_pages=len(page_texts),
                    )
                c_page_ids.append(page_id)
                page_entries.append(
                    {
                        "page_id": page_id,
                        "circular_no": version.circular_no,
                        "chain_id": chain.chain_id,
                        "page_num": p_num,
                        "total_pages": len(page_texts),
                        "issue_date": version.issue_date,
                        "degradation_tier": tier,
                        "image_path": img_rel,
                        "markdown": md_text,
                    }
                )

            circular_entries.append(
                {
                    "circular_no": version.circular_no,
                    "chain_id": chain.chain_id,
                    "subject": chain.subject,
                    "issue_date": version.issue_date,
                    "relation": version.relation,
                    "target_circular": prev.circular_no if prev else None,
                    "degradation_tier": tier,
                    "page_ids": c_page_ids,
                }
            )

    questions = build_questions(tier_by_circular)
    corpus = {
        "meta": {
            "synthetic": True,
            "regulator": "Meridian Financial & Credit Authority (MFCA - Fictional)",
            "seed": seed,
            "num_chains": len(CHAIN_SPECS),
            "num_circulars": len(circular_entries),
            "num_pages": len(page_entries),
            "num_questions": len(questions),
        },
        "circulars": circular_entries,
        "pages": page_entries,
    }

    (out_root / "corpus.json").write_text(
        json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_root / "questions.json").write_text(
        json.dumps([q.to_dict() for q in questions], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return corpus

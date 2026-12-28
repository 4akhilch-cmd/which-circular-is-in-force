"""Deterministic generation of 120 benchmark questions across 5 question types."""

from __future__ import annotations

from datetime import date, timedelta

from inforce.models import Question
from inforce.synth.templates import CHAIN_SPECS, ChainSpec, VersionSpec

NOT_FOUND_PROMPTS: tuple[str, ...] = (
    "What is the MFCA capital adequacy requirement for cryptocurrency staking custodians?",
    "What is the minimum maritime hull reinsurance retention ratio under MFCA rules?",
    "What is the MFCA aviation fuel derivative hedging margin ceiling?",
    "What is the sovereign gold bond early redemption lock-in period under MFCA?",
    "What is the agricultural warehouse receipt collateral haircut prescribed by MFCA?",
    "What is the MFCA statutory limit on offshore satellite spectrum leasing loans?",
    "What is the maximum solar panel tariff securitization tenor permitted by MFCA?",
    "What is the MFCA minimum reserve requirement for municipal water utility bonds?",
    "What is the prescribed MFCA fee cap for biometric passport verification kiosks?",
    "What is the MFCA mandatory downtime ceiling for railway freight clearinghouses?",
    "What is the MFCA carbon credit spot auction settlement fee for steel producers?",
    "What is the minimum MFCA solvency margin for pet health micro-insurance pools?",
    "What is the MFCA maximum leverage ratio for residential rooftop battery leases?",
    "What is the MFCA cooling-off period for fractional commercial timber trusts?",
    "What is the MFCA annual reporting fee for autonomous drone delivery insurers?",
    "What is the MFCA minimum liquidity buffer for film production completion bonds?",
    "What is the MFCA maximum penalty for delayed geothermal royalty filings?",
    "What is the MFCA prescribed margin for deep-sea mineral exploration letters of credit?",
)


def _midpoint_date(start_iso: str, end_iso: str) -> str:
    d1 = date.fromisoformat(start_iso)
    d2 = date.fromisoformat(end_iso)
    mid = d1 + timedelta(days=max((d2 - d1).days // 2, 1))
    return mid.isoformat()


def _table_page(version: VersionSpec) -> int:
    return 2 if version.multi_page else 1


def _stale_for(
    versions: tuple[VersionSpec, ...],
    gold_val: str,
    getter: str,
) -> tuple[str, ...]:
    vals: list[str] = []
    for v in versions:
        val = getattr(v, getter)
        if val != gold_val and val not in vals:
            vals.append(val)
    return tuple(vals)


def build_questions(tier_by_circular: dict[str, str]) -> list[Question]:
    """Generate exactly 120 deterministic questions across all 5 benchmark categories."""
    questions: list[Question] = []
    q_idx = 1

    def next_id(prefix: str) -> str:
        nonlocal q_idx
        qid = f"Q{q_idx:03d}_{prefix}"
        q_idx += 1
        return qid

    for chain in CHAIN_SPECS:
        latest = chain.versions[-1]
        prev = chain.versions[-2]
        first = chain.versions[0]
        second = chain.versions[1]
        tier = tier_by_circular.get(latest.circular_no, "clean")

        # 1. CURRENT (3 per chain = 36)
        questions.append(
            Question(
                question_id=next_id("current"),
                question=chain.primary_question,
                qtype="current",
                gold_answer=latest.primary_value,
                gold_circular=latest.circular_no,
                gold_page=1,
                gold_replaced_value=prev.primary_value,
                stale_values=_stale_for(chain.versions[:-1], latest.primary_value, "primary_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier,
            )
        )
        questions.append(
            Question(
                question_id=next_id("current"),
                question=chain.secondary_question,
                qtype="current",
                gold_answer=latest.secondary_value,
                gold_circular=latest.circular_no,
                gold_page=1,
                gold_replaced_value=prev.secondary_value,
                stale_values=_stale_for(chain.versions[:-1], latest.secondary_value, "secondary_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier,
            )
        )
        questions.append(
            Question(
                question_id=next_id("current"),
                question=chain.tier2_question,
                qtype="current",
                gold_answer=latest.tier2_value,
                gold_circular=latest.circular_no,
                gold_page=_table_page(latest),
                gold_replaced_value=prev.tier2_value,
                stale_values=_stale_for(chain.versions[:-1], latest.tier2_value, "tier2_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier,
            )
        )

        # 2. AS-OF-DATE (2 per chain = 24)
        as_of_first = _midpoint_date(first.issue_date, second.issue_date)
        questions.append(
            Question(
                question_id=next_id("as_of"),
                question=f"As of {as_of_first}, {chain.primary_question[0].lower()}{chain.primary_question[1:]}",
                qtype="as_of_date",
                gold_answer=first.primary_value,
                gold_circular=first.circular_no,
                gold_page=1,
                as_of=as_of_first,
                stale_values=_stale_for(chain.versions[1:], first.primary_value, "primary_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier_by_circular.get(first.circular_no, "clean"),
            )
        )
        as_of_second = _midpoint_date(second.issue_date, chain.versions[2].issue_date)
        questions.append(
            Question(
                question_id=next_id("as_of"),
                question=f"As of {as_of_second}, {chain.tier2_question[0].lower()}{chain.tier2_question[1:]}",
                qtype="as_of_date",
                gold_answer=second.tier2_value,
                gold_circular=second.circular_no,
                gold_page=_table_page(second),
                as_of=as_of_second,
                stale_values=_stale_for(
                    (first,) + chain.versions[2:], second.tier2_value, "tier2_value"
                ),
                chain_id=chain.chain_id,
                degradation_tier=tier_by_circular.get(second.circular_no, "clean"),
            )
        )

        # 3. WHAT-CHANGED (2 per chain = 24)
        questions.append(
            Question(
                question_id=next_id("changed"),
                question=f"What changed for the {chain.primary_label.lower()} in the latest circular?",
                qtype="what_changed",
                gold_answer=latest.primary_value,
                gold_circular=latest.circular_no,
                gold_page=1,
                gold_replaced_value=prev.primary_value,
                stale_values=_stale_for(chain.versions[:-1], latest.primary_value, "primary_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier,
            )
        )
        tier2_name = chain.tier_rows[1][0]
        questions.append(
            Question(
                question_id=next_id("changed"),
                question=f"What changed for {tier2_name} in the {chain.table_title.lower()}?",
                qtype="what_changed",
                gold_answer=latest.tier2_value,
                gold_circular=latest.circular_no,
                gold_page=_table_page(latest),
                gold_replaced_value=prev.tier2_value,
                stale_values=_stale_for(chain.versions[:-1], latest.tier2_value, "tier2_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier,
            )
        )

    # 4. NOT-FOUND (18)
    for prompt in NOT_FOUND_PROMPTS:
        questions.append(
            Question(
                question_id=next_id("not_found"),
                question=prompt,
                qtype="not_found",
                gold_answer="not found",
                gold_circular=None,
                gold_page=None,
                chain_id="none",
                degradation_tier="clean",
            )
        )

    # 5. HINDI (18: 12 primary across all chains + 6 secondary on first 6 chains)
    for idx, chain in enumerate(CHAIN_SPECS):
        latest = chain.versions[-1]
        prev = chain.versions[-2]
        tier = tier_by_circular.get(latest.circular_no, "clean")
        questions.append(
            Question(
                question_id=next_id("hindi"),
                question=chain.hindi_primary_question,
                qtype="hindi",
                gold_answer=latest.primary_value,
                gold_circular=latest.circular_no,
                gold_page=1,
                gold_replaced_value=prev.primary_value,
                stale_values=_stale_for(chain.versions[:-1], latest.primary_value, "primary_value"),
                chain_id=chain.chain_id,
                degradation_tier=tier,
            )
        )
        if idx < 6:
            questions.append(
                Question(
                    question_id=next_id("hindi"),
                    question=chain.hindi_secondary_question,
                    qtype="hindi",
                    gold_answer=latest.secondary_value,
                    gold_circular=latest.circular_no,
                    gold_page=1,
                    gold_replaced_value=prev.secondary_value,
                    stale_values=_stale_for(
                        chain.versions[:-1], latest.secondary_value, "secondary_value"
                    ),
                    chain_id=chain.chain_id,
                    degradation_tier=tier,
                )
            )

    return questions

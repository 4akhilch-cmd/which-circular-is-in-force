"""Everyday questions are matched to the rule names on the pages, and other subjects are left alone."""

from __future__ import annotations

from datetime import date

import pytest

from inforce.everyday import as_rule_question, period_end, rule_names
from inforce.live_ask import ask_live

PAGE = "Entities shall comply with the Rural Branch Overnight Cash Retention Limit: INR 24 lakh.\nAlso maintain the Merchant QR Settlement Window 2 days."


def test_rule_names_come_from_the_page() -> None:
    assert rule_names([PAGE, PAGE]) == ["Rural Branch Overnight Cash Retention Limit", "Merchant QR Settlement Window"]


def test_question_is_reworded_only_when_every_subject_word_fits() -> None:
    names = rule_names([PAGE])
    assert as_rule_question("How much cash can a village branch keep overnight?", names) == f"What is the {names[0]}?"
    assert as_rule_question("What changed for merchant payments?", names) == f"What changed for the {names[1]}?"
    assert as_rule_question("rural branch opening times", names) is None
    assert as_rule_question("how long?", names) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [("limit in 2022", date(2022, 12, 31)), ("limit in February 2024", date(2024, 2, 29)), ("MFCA/2025/CIR/007", None)],
)
def test_period_end(text: str, expected: date | None) -> None:
    assert period_end(text) == expected


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("How much cash can a village branch keep overnight?", "INR 24 lakh"),
        ("How soon must a cyber attack be reported?", "3 hours"),
        ("How long does a bank have to resolve a complaint?", "7 days"),
        ("wallet limit in 2022", "INR 35,000"),
        ("What was the LCR in January 2022?", "90%"),
        ("How much money can I keep in a digital wallet?", "not found"),
        ("wallet transaction limit", "INR 75,000"),
        ("Tell me the wallet transaction limit", "INR 75,000"),
        ("KYC wallet limit", "INR 75,000"),
        ("KYC documents", "not found"),
        ("What is the maximum I can pay with my wallet?", "INR 75,000"),
        ("What is the digital wallet per-day limit?", "not found"),
        ("What is the wallet limit for supervisors?", "not found"),
        ("वॉलेट पर कितना ब्याज मिलता है?", "not found"),
        ("home loan interest rate", "not found"),
        ("UPI transaction limit", "not found"),
        ("merchant loan cap", "not found"),
    ],
)
def test_live_answers_to_everyday_questions(question: str, answer: str) -> None:
    assert ask_live(question)["inforce"]["answer"] == answer

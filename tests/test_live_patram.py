"""Patram's own recorded answers, and the rules suggested after "not found"."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inforce.eval.metrics import normalize_value
from inforce.live_ask import ask_live

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ("question", "answer", "document"),
    [
        ("How much cash can a village branch keep overnight?", "INR 24 lakh", "MFCA/2025/CIR/017"),
        ("How soon must a cyber attack be reported?", "3 hours", "MFCA/2025/CIR/040"),
        ("what changed in the complaint window", "7 days (earlier: 10 days)", "MFCA/2024/CIR/023"),
    ],
)
def test_everyday_wording_shows_what_patram_answered(question: str, answer: str, document: str) -> None:
    own = ask_live(question)["patram"]
    assert own["answer"] == answer
    assert own["document"] == document
    assert own["asked"]


def test_most_recorded_questions_show_patrams_answer_and_misses_are_not_hidden() -> None:
    questions = json.loads((ROOT / "synth_corpus" / "questions.json").read_text(encoding="utf-8"))
    asked = [q for q in questions if q["qtype"] != "not_found"]
    shown = [(q, own) for q in asked if (own := ask_live(q["question"], q["as_of"])["patram"])]
    right = [q for q, own in shown if normalize_value(q["gold_answer"]) in normalize_value(own["answer"])]
    assert len(shown) >= 0.95 * len(asked)
    assert len(right) >= 0.9 * len(shown)
    assert any(own["answer"] == "not found" for _, own in shown)


def test_no_patram_answer_when_it_was_never_asked() -> None:
    assert ask_live("What is the capital of France?")["patram"] is None


def test_not_found_suggests_only_the_closest_rules() -> None:
    nearby = ask_live("How much money can I keep in a digital wallet?")["nearby"]
    assert nearby
    assert all("Wallet" in name for name in nearby)
    assert ask_live("What is the capital of France?")["nearby"] == []
    assert ask_live("What is the green bond minimum allocation?")["nearby"] == []

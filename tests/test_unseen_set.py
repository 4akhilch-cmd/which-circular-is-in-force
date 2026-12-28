"""The second and third test sets: right size, every page present, nothing shared between sets."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = json.loads((ROOT / "unseen_corpus" / "corpus.json").read_text(encoding="utf-8"))
QUESTIONS = json.loads((ROOT / "unseen_corpus" / "questions.json").read_text(encoding="utf-8"))
QUESTIONS = QUESTIONS["questions"] if isinstance(QUESTIONS, dict) else QUESTIONS


def test_set_has_the_reported_size():
    assert (len(CORPUS["circulars"]), len(CORPUS["pages"]), len(QUESTIONS)) == (30, 45, 100)


def test_every_page_image_exists():
    missing = [p["page_id"] for p in CORPUS["pages"] if not (ROOT / "unseen_corpus" / "pages" / f"{p['page_id']}.png").is_file()]
    assert missing == []


def test_no_circular_is_shared_with_the_first_set():
    first = json.loads((ROOT / "synth_corpus" / "corpus.json").read_text(encoding="utf-8"))
    assert not {c["circular_no"] for c in CORPUS["circulars"]} & {c["circular_no"] for c in first["circulars"]}
    assert not {c["subject"] for c in CORPUS["circulars"]} & {c["subject"] for c in first["circulars"]}


def test_third_set_is_complete_and_shares_nothing():
    third = json.loads((ROOT / "third_corpus" / "corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((ROOT / "third_corpus" / "questions.json").read_text(encoding="utf-8"))
    questions = questions["questions"] if isinstance(questions, dict) else questions
    assert (len(third["circulars"]), len(third["pages"]), len(questions)) == (24, 34, 80)
    assert all((ROOT / "third_corpus" / "pages" / f"{p['page_id']}.png").is_file() for p in third["pages"])
    first = json.loads((ROOT / "synth_corpus" / "corpus.json").read_text(encoding="utf-8"))
    assert not {c["subject"] for c in third["circulars"]} & {c["subject"] for c in CORPUS["circulars"] + first["circulars"]}
    assert not {q["question"] for q in questions} & {q["question"] for q in QUESTIONS}

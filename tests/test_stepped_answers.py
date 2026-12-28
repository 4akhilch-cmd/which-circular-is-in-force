"""Patram answering one page and one simple question at a time."""

from datetime import date

import pytest

from inforce.answer.stepped import (
    SteppedPatramAnswerer,
    build_step_prompt,
    clean_step_answer,
    is_change_question,
    replay_steps,
    record_steps,
)
from inforce.links.chain import SupersessionChain
from inforce.models import Chunk, CircularMeta, RetrievalHit, SupersessionLink
from inforce.readers.cached import CacheStore
from inforce.retrieve.chunkers import PageInput

NEW, OLD = "X/2025/2", "X/2024/1"


def chain() -> SupersessionChain:
    return SupersessionChain(
        [
            CircularMeta(OLD, date(2024, 1, 1)),
            CircularMeta(NEW, date(2025, 1, 1), links=(SupersessionLink(NEW, OLD, "supersedes"),)),
        ]
    )


def hit(name: str, page: int = 1) -> RetrievalHit:
    return RetrievalHit(Chunk(f"{name}#{page}", name, f"{name}#{page}", page, f"The fee under {name}", "page"), 1.0, 1)


def answerer(replies: dict[str, str], seen: list) -> SteppedPatramAnswerer:
    def ask(prompt: str, chunk: Chunk) -> str:
        seen.append((chunk.page_id, prompt))
        return replies.get(chunk.page_id, "not found")

    return SteppedPatramAnswerer(ask)


def test_moves_to_the_next_page_after_a_miss() -> None:
    seen: list = []
    got = answerer({f"{NEW}#2": "INR 500"}, seen).answer("What is the fee?", [hit(NEW, 1), hit(NEW, 2)], chain())
    assert (got.answer, got.citations[0].page_num) == ("INR 500", 2)
    assert len(seen) == 2


def test_says_not_found_after_three_pages() -> None:
    seen: list = []
    got = answerer({}, seen).answer("What is the fee?", [hit(NEW, n) for n in range(1, 6)], chain())
    assert got.is_not_found and got.answer == "not found" and not got.citations
    assert len(seen) == 3
    assert answerer({}, seen).answer("What is the fee?", [], chain()).is_not_found


def test_the_date_is_not_passed_to_patram() -> None:
    seen: list = []
    answerer({f"{OLD}#1": "INR 300"}, seen).answer("As of 2024-05-01, what is the fee?", [hit(OLD)], chain())
    assert "2024-05-01" not in seen[0][1]


def test_a_change_question_reads_both_versions() -> None:
    seen: list = []
    pages = {OLD: [PageInput(page_id=f"{OLD}#1", circular_no=OLD, page_num=1, text="The fee is INR 300")]}
    got = answerer({f"{NEW}#1": "INR 500", f"{OLD}#1": "INR 300"}, seen).answer(
        "How did the fee change?", [hit(NEW)], chain(), pages_by_circular=pages
    )
    assert got.answer.startswith("INR 500 (earlier: INR 300)")
    assert got.replaced_value == "INR 300"
    assert [c.circular_no for c in got.citations] == [NEW, OLD]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("not found", None),
        ("Not found [X/2025/2, p. 1]", None),
        ("The page does not mention a fee.", None),
        ("", None),
        ("BIR 500 [X/2025/2, p. 1]", "INR 500"),
        ("₹R 500", "INR 500"),
        ("EUR 500", "EUR 500"),
        ("15 days", "15 days"),
    ],
)
def test_cleaning_a_reply(raw: str, expected: str | None) -> None:
    assert clean_step_answer(raw) == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What changed in the fee?", True),
        ("What was the fee before it was revised?", True),
        ("What is the fee?", False),
        ("What is the rate for short-term deposits?", False),
    ],
)
def test_spotting_change_questions(question: str, expected: bool) -> None:
    assert is_change_question(question) is expected


def test_replies_are_recorded_once_and_replayed() -> None:
    class Model:
        calls = 0

        def generate(self, prompt: str, image_path: str) -> str:
            self.calls += 1
            return "INR 500"

    store, model, chunk = CacheStore(), Model(), hit(NEW).chunk
    prompt = build_step_prompt("What is the fee?", chunk, compare=False)
    ask = record_steps(store, model)
    assert ask(prompt, chunk) == ask(prompt, chunk) == replay_steps(store)(prompt, chunk) == "INR 500"
    assert model.calls == 1
    with pytest.raises(KeyError, match="No recorded Patram reply"):
        replay_steps(store)("another prompt", chunk)


def test_a_page_in_two_halves_is_read_as_one_page() -> None:
    from PIL import Image

    from inforce.models import PageText
    from inforce.readers.patram import CroppedPatramReader

    class Half:
        name, mode, heights = "patram_markdown", "markdown", []

        def read(self, image, page_id):
            self.heights.append(image.size[1])
            return PageText(page_id, f"part {len(self.heights)}", self.name, self.mode, {"truncated": False})

    base = Half()
    page = CroppedPatramReader(base).read(Image.new("RGB", (100, 200)), page_id="p1")
    assert page.text == "part 1\n\npart 2" and page.reader_name == "patram_markdown_crops"
    assert base.heights == [110, 110]

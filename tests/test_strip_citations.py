"""The page reference at the end of an answer is not part of the answer when it is scored."""

import pytest

from inforce.benchmarks.common import strip_page_citations


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("42% [report.pdf, p. 6]", "42%"),
        ("42% [report.pdf, p. 6] [report.pdf, p. 7]", "42%"),
        ("[1] Smith and Jones", "[1] Smith and Jones"),
        ("page 6", "page 6"),
    ],
)
def test_only_page_references_are_removed(answer: str, expected: str) -> None:
    assert strip_page_citations(answer) == expected

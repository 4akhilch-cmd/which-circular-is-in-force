"""Rules added on 28 Dec 2026: row labels, table titles, header numbers and links by quoted date."""

from inforce.answer.candidates import best_line_and_value
from inforce.links.chain import build_chain_from_pages
from inforce.models import PageText

PAGE = """Circular No.: ABCD/2025/CIR/009
**Circular No.:** ABCD/2025/CIR/009

All lenders shall comply with the Base Vehicle Loan Margin: 12%.

Vehicle Loan Margin Schedule

| Band | Loan size | Margin |
|---|---|---|
| Band 1 | Up to INR 5 lakh | 15% |
| Band 2 | Above INR 5 lakh | 20% |
"""


def test_named_row_beats_similar_prose():
    assert best_line_and_value(PAGE, "What is the base vehicle loan margin for Band 2?")[1] == "20%"


def test_question_without_a_row_label_still_uses_prose():
    assert best_line_and_value(PAGE, "What is the base vehicle loan margin?")[1] == "12%"


def test_circular_number_is_never_the_answer():
    assert best_line_and_value(PAGE, "What does this circular say?")[1] != "ABCD/2025/CIR/009"


def _chain(old_date="2021-08-05", old_title="Late Fee Rules"):
    old = f"Circular No.: ABCD/2021/C/011\nEffective Date: {old_date}\nSubject: {old_title}\nLate fee: 10%."
    new = ("Circular No.: ABCD/2023/CIR/012\nEffective Date: 2023-04-01\nSubject: Late Fee Rules\n"
           "Issued in supersession of ABCD/2021/CIR/011 dated 2021-08-05.\nLate fee: 15%.")
    pages = {d: [PageText(page_id=d, text=t, reader_name="x")] for d, t in (("doc_0", old), ("doc_1", new))}
    return build_chain_from_pages(pages)[0]


def test_misread_number_is_linked_by_quoted_date_and_title():
    assert _chain().status("doc_0") == "superseded"


def test_no_link_when_date_or_title_differs():
    assert _chain(old_date="2021-08-06").status("doc_0") == "current"
    assert _chain(old_title="Branch Hours").status("doc_0") == "current"

"""Tests for applying clause amendments as of a date, pending notices, and uncertainty."""

from __future__ import annotations

from datetime import date

from inforce.clauses import (
    apply_amendments,
    parse_amendment_pages,
    parse_base_pages,
    query_clause,
)


def _sample_base_and_amendment():
    base = parse_base_pages(
        [
            (
                1,
                "Chapter-I Preliminary\n"
                "1. Short title of sample rules.\n"
                "2. Applicability to sample institutions.\n"
                "Provided that Tier-A units are exempt from Chapter-II.\n"
                "3. Multi-proviso rule.\n"
                "Provided that condition one applies.\n"
                "Provided that condition two applies.\n"
                "4. Definitions:\n"
                "(1) 'Alpha' means initial term.\n"
                "(2) 'Beta' means second term.\n",
            ),
            (
                2,
                "Chapter-II Old Risk Title\n"
                "5. Keep old guidance. Refer to 'Legacy Manual'.\n"
                "6. Single body paragraph with no sub-paragraphs.\n"
                "7. The RMC shall oversee limits.\n"
                "8. The RMC and RMCB shall coordinate.\n"
                "9. Legacy paragraph nine.\n"
                "10. Legacy paragraph ten.\n",
            ),
        ],
        source_file="base_sample.html",
    )
    amend = parse_amendment_pages(
        [
            (
                1,
                "(1) These Directions shall be called Sample Amendment, 2026.\n"
                "(2) These Directions shall come into effect from April 1, 2027.\n"
                "(3) These Directions shall modify Sample Rules, 2025 (hereinafter referred to as 'the said Directions'), in the manner as specified below:\n"
                "(1) For the proviso to paragraph 2 of the said Directions, the following shall be substituted, namely: -\n"
                "\"Provided that Tier-A units are exempt only from Chapter-III.\"\n"
                "(2) For the proviso to paragraph 3 of the said Directions, the following shall be substituted, namely: -\n"
                "\"Provided that ambiguous replacement.\"\n"
                "(3) Sub-paragraph (1) of paragraph 4 of the said Directions shall be deleted.\n"
                "(4) After sub-paragraph (1) of paragraph 4 of the said Directions, the following shall be inserted, namely: -\n"
                "(1a) 'Gamma' means newly added term.\n"
                "(5) In paragraph 5 of the said Directions, the sentence, \"Refer to 'Legacy Manual'.\" shall be deleted.\n"
                "(6) Sub-paragraph (1) of paragraph 6 of the said Directions shall be deleted.\n"
                "(7) Title of Chapter-II of the said Directions shall be substituted by 'New Control Title'.\n"
                "(8) In paragraphs 7 to 8 of the said Directions, 'RMC' shall be replaced by 'RMCB'.\n"
                "(9) Paragraph 9-10 of the said Directions shall be deleted.\n"
                "(10) After paragraph 10 of the said Directions, the following shall be inserted, namely: -\n"
                "10A. Brand new control paragraph.\n",
            )
        ],
        source_file="amend_sample.html",
        base_id="999",
    )
    return base, amend


def test_apply_after_effective_date_handles_all_ops_and_uncertain() -> None:
    base, amend = _sample_base_and_amendment()
    applied = apply_amendments(base, [amend], as_of=date(2027, 4, 2))

    # 1. Unchanged paragraph
    r1 = query_clause(applied, "1")
    assert r1.status == "unchanged"
    assert r1.base_citation and r1.base_citation.page == 1

    # 2. Single-proviso substitution succeeded
    r2 = query_clause(applied, "2")
    assert r2.status == "amended"
    assert "exempt only from Chapter-III" in r2.text
    assert r2.amendment_citations[0].source_file == "amend_sample.html"

    # 3. Multi-proviso substitution WITHOUT ordinal -> unapplied, NEVER GUESS!
    r3 = query_clause(applied, "3")
    assert r3.status == "uncertain"
    assert "check the original" in r3.text.lower()

    # 4. Delete 4(1) + insert 4(1a) after deleted 4(1)
    assert query_clause(applied, "4(1)").status == "deleted"
    r4a = query_clause(applied, "4(1a)")
    assert r4a.status == "inserted"
    assert "newly added term" in r4a.text

    # 5. Sentence deletion in paragraph 5
    r5 = query_clause(applied, "5")
    assert r5.status == "amended"
    assert "Legacy Manual" not in r5.text and "Keep old guidance." in r5.text

    # 6. Missing target 6(1) -> unapplied; both 6(1) and parent 6 answer check the original
    r6_1 = query_clause(applied, "6(1)")
    assert r6_1.status == "uncertain" and "check the original" in r6_1.text.lower()
    r6 = query_clause(applied, "6")
    assert r6.status == "uncertain" and "check the original" in r6.text.lower()

    # 7. Chapter rename
    rch = query_clause(applied, "Chapter-II")
    assert rch.status == "amended" and "New Control Title" in rch.text

    # 8. Word replacement across range 7..8 respects word boundaries (RMCB does NOT become RMCBB)
    assert "RMCB shall oversee" in query_clause(applied, "7").text
    r8 = query_clause(applied, "8")
    assert "RMCBB" not in r8.text and "The RMCB and RMCB shall coordinate." in r8.text

    # 9. Range deletion 9-10 + insert 10A after deleted 10
    assert query_clause(applied, "9").status == "deleted"
    assert query_clause(applied, "10").status == "deleted"
    r10a = query_clause(applied, "10A")
    assert r10a.status == "inserted" and "Brand new control" in r10a.text


def test_apply_before_effective_date_returns_old_text_with_pending_notice() -> None:
    base, amend = _sample_base_and_amendment()
    applied = apply_amendments(base, [amend], as_of=date(2027, 1, 15))

    # Existing paragraph with future deletion still shows old text + pending status & date
    r9 = query_clause(applied, "9")
    assert r9.status == "pending"
    assert "Legacy paragraph nine." in r9.text
    assert "2027-04-01" in r9.note
    assert r9.pending_changes[0].effective_date == date(2027, 4, 1)
    assert r9.base_citation and r9.base_citation.source_file == "base_sample.html"

    # Future inserted paragraph is reported as pending insertion
    r10a = query_clause(applied, "10A")
    assert r10a.status == "pending"
    assert "2027-04-01" in r10a.text

    # Untouched paragraph stays unchanged
    assert query_clause(applied, "1").status == "unchanged"

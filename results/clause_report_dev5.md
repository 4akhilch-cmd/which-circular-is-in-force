# AG-05 Clause-Level As-Of Report (Dev-5 Pairs)

Developed strictly against `rbi_13796.html`..`rbi_13800.html` and their linked base Master Directions (`md_13129`, `md_13099`, `md_13082`, `md_13057`, `md_12966`). Held-out files `rbi_13801`..`rbi_13805` and their bases were never opened, printed, or tested.

## What Works
- **Encoding & base HTML loading** (`inforce/loaders/rbi_html.py`, `rbi.py`): detects HTML charset and recovers stray cp1252 bytes (`0` U+FFFD across all 5 dev pairs), isolates `tr.tablecontent2` for both `#NotificationUser` amendments and base Master Directions, and extracts `BS_ViewMasDirections.aspx?id=<id>` links.
- **Base document tree** (`inforce/clauses/base_parser.py`): parses chapters, sections, paragraphs, sub-paragraphs, clauses, sub-clauses, and provisos with rendered source page numbers; keeps nested numeric lists inside inserted paragraphs (e.g. `1. Objective` under `26K`) attached as sub-paragraphs rather than colliding with top-level paragraph `1`.
- **Amendment parser** (`amendment_ops.py`, `amendment_parser.py`): extracts effective dates, base links/titles, and classifies `substitute_words`, `delete_text`, `substitute_proviso`/`delete_proviso`/`insert_proviso`, `substitute_node`, `insert_after`/`insert_before`, `delete` (single, ranges, lists), and `rename_chapter`, marking unrecognized instructions `unparsed` with reason.
- **As-of engine & CLI** (`apply.py`, `cli.py`): applies amendments effective `<= as_of`, reports old in-force text with `pending` status and effective date before activation, flags paragraphs touched by any unapplied operation as `uncertain` (`"check the original"`), and exposes `python -m inforce clause <base> <amendments...> --para <ref> --as-of <date>`.

## Dev-5 `clause_report.py` Results

| Amendment | Base | Effective | IndepItems | OpsFound | Missed | Applied | Unapplied |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `rbi_13796.html` | `md_13129.html` | 2027-04-01 | 8 | 8 | 0 | 6 | 2 |
| `rbi_13797.html` | `md_13099.html` | 2027-04-01 | 8 | 8 | 0 | 8 | 0 |
| `rbi_13798.html` | `md_13082.html` | 2027-04-01 | 4 | 4 | 0 | 4 | 0 |
| `rbi_13799.html` | `md_13057.html` | 2027-04-01 | 9 | 9 | 0 | 9 | 0 |
| `rbi_13800.html` | `md_12966.html` | 2027-07-01 | 3 | 3 | 0 | 3 | 0 |
| **TOTAL** | **5 pairs** | - | **32** | **32** | **0** | **30** | **2** |

## Unapplied Operations & Known Weaknesses
1. **`rbi_13796.html -> md_13129.html`, op 1 (`substitute_proviso`, target `3`)**: `md_13129` paragraph 3 has **2 provisos**, and the instruction says `"For the proviso to paragraph 3"` without specifying first or second. Refused as ambiguous (`uncertain` -> `"check the original"`).
2. **`rbi_13796.html -> md_13129.html`, op 2 (`delete`, target `6(1)`)**: `md_13129` paragraph 6 has no sub-paragraphs (`5` is Definitions, `6` is a single paragraph). Refused as unanchored (`uncertain` -> `"check the original"` for both `6(1)` and `6`).
3. **Known parser/apply limits on unseen styles**:
   - Table/Annex-level amendments (e.g., modifying rows inside Annex I or Schedules) are not structured into the clause tree and will fall back to `unparsed`/`uncertain`.
   - Multi-paragraph `substitute_node` replacements that rewrite a paragraph together with newly structured sub-paragraphs currently replace the parent node text rather than rebuilding child sub-nodes.
   - Deeply nested sub-amendment layouts beyond one `(a)/(b)` scope level or unquoted inline word substitutions may classify as `unparsed` (never guessed).
4. **Slow test fix**: `test_synthetic_corpus_is_deterministic_and_complete` previously rendered all ~60 pages twice with Pillow `optimize=True` (>100s on busy CPU). Caching font/watermark overlays, switching to `compress_level=1`, and testing PNG determinism across one sample page per degradation tier reduced the full 44-test pytest suite to ~4.1s.

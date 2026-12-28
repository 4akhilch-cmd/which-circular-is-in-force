# Public Benchmark Results: mmlongbench (all)

- **Seed**: `42` | **Examples**: `208` across `27` documents
- **Model**: `/tmp/patram` (revision: `local:patram`)
- **Simulated outputs**: `False`
- **Bootstrap**: paired, clustered by **document** (resampling whole documents, `1000` resamples, seed `42`)
- **Licence**: Licence to check (not verified offline): inspect the dataset card at https://huggingface.co/datasets/yubo2333/MMLongBench-Doc for current terms and licensing before downloading or redistributing.
- **Selection rule (disclosed bias)**: Deterministic fixed-seed (seed=42) round-robin stratified selection by doc_type under max_pages=600, preferring shorter documents (ordered within each doc_type by exact page count when known, otherwise max(evidence_pages) lower bound, PDF file size, and seeded tie-breaker). Disclosed bias: over-represents shorter documents relative to the full MMLongBench-Doc corpus (~47 pages/doc average).

## Reproducibility and Column Provenance

- **Recomputed from committed per-question rows**: `R@1`, `R@3`, `R@5`, `MRR` (from `retrieved_page_ids` and `gold_evidence_pages`), `Cit` (from `cited_page_id`, `gold_evidence_pages`, `abstained`, and `answerable`), `Abst P/R` (from `abstained` and `answerable`), and all document-clustered paired bootstrap 95% CIs.
- **Aggregated from frozen per-question scores**: `ANLS` and `EM` (per-question `anls` and `em` were scored against gold answers during export and frozen because MMLongBench-Doc states no licence, so gold answer text, question text, and page text are not redistributed).
- **Note**: MMLongBench-Doc states no dataset licence on its Hugging Face card, so page text, question text, and gold answer text are not redistributed. Per-question ANLS and EM scores were computed against gold answers during export and frozen in cache/mmlongbench_runs.json; all retrieval, citation, abstention, and clustered bootstrap metrics are recomputed directly from the committed per-question rows.

## Configuration Matrix

| Reader | Chunker | Scope | Answerer | Retrieval | Status | ANLS* | EM* | R@1 | R@3 | R@5 | MRR | Cit | Abst P/R |
| --- | --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `patram_markdown` | `element` | `per_doc` | `patram_vlm` | `bm25` | ok |  31.1% |  27.4% |  43.9% |  66.2% |  72.5% |  66.0% |  44.7% |  27.2%/ 75.6% |
| `patram_markdown` | `element` | `pooled` | `patram_vlm` | `bm25` | ok |  30.4% |  26.9% |  42.2% |  55.4% |  56.5% |  54.7% |  41.3% |  26.1%/ 75.6% |
| `tesseract` | `element` | `per_doc` | `patram_vlm` | `bm25` | ok |  28.3% |  24.0% |  37.0% |  57.7% |  63.3% |  55.8% |  39.9% |  25.8%/ 75.6% |
| `tesseract` | `element` | `pooled` | `patram_vlm` | `bm25` | ok |  25.8% |  22.6% |  30.2% |  46.3% |  49.8% |  43.7% |  32.7% |  22.4%/ 73.2% |
| `docling` | `element` | `per_doc` | `patram_vlm` | `bm25` | ok |  26.2% |  24.5% |  34.4% |  56.2% |  59.8% |  54.5% |  37.0% |  23.3%/ 75.6% |
| `docling` | `element` | `pooled` | `patram_vlm` | `bm25` | ok |  25.2% |  23.1% |  32.0% |  43.5% |  47.7% |  43.9% |  33.2% |  22.7%/ 78.0% |
| `patram_markdown` | `page` | `per_doc` | `patram_steps` | `bm25` | ok |  31.4% |  28.4% |  47.3% |  66.5% |  75.6% |  67.2% |  44.2% |  26.6%/ 61.0% |
| `patram_markdown` | `element` | `per_doc` | `extractive_baseline` | `bm25` | ok |   3.8% |   4.3% |  43.9% |  66.2% |  72.5% |  66.0% |  26.4% |  20.0%/ 19.5% |
| `patram_markdown` | `element` | `pooled` | `extractive_baseline` | `bm25` | ok |   3.4% |   3.8% |  42.2% |  55.4% |  56.5% |  54.7% |  23.6% |  25.0%/ 17.1% |
| `tesseract` | `element` | `per_doc` | `extractive_baseline` | `bm25` | ok |   3.6% |   3.4% |  37.0% |  57.7% |  63.3% |  55.8% |  29.8% |  16.3%/ 17.1% |
| `tesseract` | `element` | `pooled` | `extractive_baseline` | `bm25` | ok |   4.6% |   4.3% |  30.2% |  46.3% |  49.8% |  43.7% |  26.0% |  30.0%/ 22.0% |
| `docling` | `element` | `per_doc` | `extractive_baseline` | `bm25` | ok |   5.7% |   5.3% |  34.4% |  56.2% |  59.8% |  54.5% |  21.6% |  16.3%/ 19.5% |
| `docling` | `element` | `pooled` | `extractive_baseline` | `bm25` | ok |   3.3% |   2.9% |  32.0% |  43.5% |  47.7% |  43.9% |  18.3% |  15.6%/ 12.2% |

*`ANLS*` and `EM*` are aggregated from frozen per-question scores; all other columns are recomputed directly from the committed rows.*

## Paired Bootstrap 95% CIs (patram_markdown - baseline, clustered by document)

| Baseline (A) | Treatment (B) | Metric | Mean A | Mean B | Delta (B-A) | 95% CI | Docs | Pairs |
| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tesseract|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `recall_at_5` |  63.3% |  72.5% |  +9.2 pp | [ +3.4, +16.0] pp | 27 | 164 |
| `tesseract|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `mrr` |  55.8% |  66.0% | +10.3 pp | [ +5.1, +15.9] pp | 27 | 164 |
| `tesseract|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `citation_correct` |  39.9% |  44.7% |  +4.8 pp | [ -0.5, +10.1] pp | 27 | 208 |
| `tesseract|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `anls` |  28.3% |  31.1% |  +2.8 pp | [ -1.3,  +7.4] pp | 27 | 208 |
| `docling|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `recall_at_5` |  59.8% |  72.5% | +12.7 pp | [ +6.2, +20.5] pp | 27 | 164 |
| `docling|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `mrr` |  54.5% |  66.0% | +11.5 pp | [ +5.7, +18.3] pp | 27 | 164 |
| `docling|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `citation_correct` |  37.0% |  44.7% |  +7.7 pp | [ +2.7, +13.6] pp | 27 | 208 |
| `docling|element|per_doc|bm25|patram_vlm` | `patram_markdown|element|per_doc|bm25|patram_vlm` | `anls` |  26.2% |  31.1% |  +5.0 pp | [ +1.6,  +8.8] pp | 27 | 208 |
| `tesseract|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `recall_at_5` |  49.8% |  56.5% |  +6.7 pp | [ +0.9, +13.7] pp | 27 | 164 |
| `tesseract|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `mrr` |  43.7% |  54.7% | +11.0 pp | [ +5.2, +16.5] pp | 27 | 164 |
| `tesseract|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `citation_correct` |  32.7% |  41.3% |  +8.7 pp | [ +2.5, +14.9] pp | 27 | 208 |
| `tesseract|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `anls` |  25.8% |  30.4% |  +4.6 pp | [ +0.5,  +9.4] pp | 27 | 208 |
| `docling|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `recall_at_5` |  47.7% |  56.5% |  +8.8 pp | [ +2.3, +16.4] pp | 27 | 164 |
| `docling|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `mrr` |  43.9% |  54.7% | +10.8 pp | [ +4.7, +18.2] pp | 27 | 164 |
| `docling|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `citation_correct` |  33.2% |  41.3% |  +8.2 pp | [ +1.9, +15.3] pp | 27 | 208 |
| `docling|element|pooled|bm25|patram_vlm` | `patram_markdown|element|pooled|bm25|patram_vlm` | `anls` |  25.2% |  30.4% |  +5.2 pp | [ +1.1, +10.3] pp | 27 | 208 |
| `tesseract|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `recall_at_5` |  63.3% |  72.5% |  +9.2 pp | [ +3.4, +16.0] pp | 27 | 164 |
| `tesseract|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `mrr` |  55.8% |  66.0% | +10.3 pp | [ +5.1, +15.9] pp | 27 | 164 |
| `tesseract|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `citation_correct` |  29.8% |  26.4% |  -3.4 pp | [ -9.6,  +3.2] pp | 27 | 208 |
| `tesseract|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `anls` |   3.6% |   3.8% |  +0.2 pp | [ -0.7,  +1.4] pp | 27 | 208 |
| `docling|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `recall_at_5` |  59.8% |  72.5% | +12.7 pp | [ +6.2, +20.5] pp | 27 | 164 |
| `docling|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `mrr` |  54.5% |  66.0% | +11.5 pp | [ +5.7, +18.3] pp | 27 | 164 |
| `docling|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `citation_correct` |  21.6% |  26.4% |  +4.8 pp | [ -1.8, +11.7] pp | 27 | 208 |
| `docling|element|per_doc|bm25|extractive_baseline` | `patram_markdown|element|per_doc|bm25|extractive_baseline` | `anls` |   5.7% |   3.8% |  -1.8 pp | [ -4.7,  +1.0] pp | 27 | 208 |
| `tesseract|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `recall_at_5` |  49.8% |  56.5% |  +6.7 pp | [ +0.9, +13.7] pp | 27 | 164 |
| `tesseract|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `mrr` |  43.7% |  54.7% | +11.0 pp | [ +5.2, +16.5] pp | 27 | 164 |
| `tesseract|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `citation_correct` |  26.0% |  23.6% |  -2.4 pp | [ -8.9,  +5.3] pp | 27 | 208 |
| `tesseract|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `anls` |   4.6% |   3.4% |  -1.2 pp | [ -4.1,  +1.4] pp | 27 | 208 |
| `docling|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `recall_at_5` |  47.7% |  56.5% |  +8.8 pp | [ +2.3, +16.4] pp | 27 | 164 |
| `docling|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `mrr` |  43.9% |  54.7% | +10.8 pp | [ +4.7, +18.2] pp | 27 | 164 |
| `docling|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `citation_correct` |  18.3% |  23.6% |  +5.3 pp | [ -1.4, +12.9] pp | 27 | 208 |
| `docling|element|pooled|bm25|extractive_baseline` | `patram_markdown|element|pooled|bm25|extractive_baseline` | `anls` |   3.3% |   3.4% |  +0.1 pp | [ -2.4,  +2.7] pp | 27 | 208 |

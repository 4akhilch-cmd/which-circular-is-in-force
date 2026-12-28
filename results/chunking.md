# Splitting pages on MMLongBench-Doc (164 questions with known pages)

Each number is the average share of a question's needed pages that was found.

## Searching one document: first page only

| Pages split by | Patram 1.5 | Tesseract | Docling |
|---|---|---|---|
| Whole page | 47.3% | 40.9% | 36.2% |
| Tables kept whole, headers repeated | 43.9% | 37.0% | 34.4% |
| Tables kept whole | 45.2% | 37.0% | 33.5% |
| Paragraphs | 46.4% | 37.0% | 34.7% |
| Fixed 600 characters | 46.5% | 38.3% | 36.0% |

## Searching one document: first five different pages

| Pages split by | Patram 1.5 | Tesseract | Docling |
|---|---|---|---|
| Whole page | 75.6% | 72.9% | 65.2% |
| Tables kept whole, headers repeated | 76.4% | 68.2% | 63.9% |
| Tables kept whole | 74.9% | 68.2% | 62.7% |
| Paragraphs | 74.5% | 68.2% | 63.4% |
| Fixed 600 characters | 74.4% | 71.5% | 63.2% |

## Searching one document: pages covered by the best five pieces

| Pages split by | Patram 1.5 | Tesseract | Docling |
|---|---|---|---|
| Whole page | 75.6% | 72.9% | 65.2% |
| Tables kept whole, headers repeated | 72.5% | 63.3% | 59.8% |
| Tables kept whole | 71.9% | 63.3% | 58.5% |
| Paragraphs | 71.0% | 63.3% | 59.3% |
| Fixed 600 characters | 67.6% | 65.6% | 60.3% |

## Searching all 27 documents together: first page only

| Pages split by | Patram 1.5 | Tesseract | Docling |
|---|---|---|---|
| Whole page | 41.8% | 34.8% | 33.8% |
| Tables kept whole, headers repeated | 42.2% | 30.2% | 32.0% |
| Tables kept whole | 41.6% | 30.2% | 31.4% |
| Paragraphs | 41.9% | 30.6% | 32.0% |
| Fixed 600 characters | 37.6% | 30.6% | 30.0% |

## Searching all 27 documents together: first five different pages

| Pages split by | Patram 1.5 | Tesseract | Docling |
|---|---|---|---|
| Whole page | 63.6% | 58.9% | 52.4% |
| Tables kept whole, headers repeated | 60.4% | 51.2% | 52.6% |
| Tables kept whole | 60.0% | 51.2% | 52.0% |
| Paragraphs | 58.8% | 51.6% | 51.7% |
| Fixed 600 characters | 60.2% | 57.3% | 54.7% |

## Searching all 27 documents together: pages covered by the best five pieces

| Pages split by | Patram 1.5 | Tesseract | Docling |
|---|---|---|---|
| Whole page | 63.6% | 58.9% | 52.4% |
| Tables kept whole, headers repeated | 56.5% | 49.8% | 47.7% |
| Tables kept whole | 57.3% | 49.7% | 47.3% |
| Paragraphs | 56.0% | 50.1% | 47.9% |
| Fixed 600 characters | 58.9% | 54.7% | 51.9% |

## By type of evidence (whole pages, top 5)

| Evidence | Questions | Patram 1.5, one document | Tesseract, one document | Docling, one document | Patram 1.5, all 27 documents together | Tesseract, all 27 documents together | Docling, all 27 documents together |
|---|---|---|---|---|---|---|---|
| Plain text | 64 | 82.9% | 80.3% | 79.3% | 64.7% | 61.6% | 60.8% |
| Tables | 49 | 75.3% | 77.4% | 75.3% | 69.0% | 65.0% | 72.1% |
| Charts | 20 | 81.0% | 76.0% | 50.0% | 72.5% | 72.5% | 42.5% |
| Figures | 45 | 71.3% | 68.2% | 56.0% | 57.6% | 47.1% | 37.8% |
| Layout | 18 | 77.6% | 59.9% | 59.9% | 52.2% | 42.8% | 27.8% |

## Patram's lead in points (95% range, whole documents resampled)

| Search | Split by | Against | Measure | Lead |
|---|---|---|---|---|
| one document | Whole page | Tesseract | first page only | 6.4 (2.1 to 11.8) |
| one document | Whole page | Tesseract | first five different pages | 2.7 (-1.1 to 6.1) |
| one document | Whole page | Docling | first page only | 11.2 (4.6 to 18.3) |
| one document | Whole page | Docling | first five different pages | 10.4 (5.1 to 16.7) |
| one document | Tables kept whole, headers repeated | Tesseract | first page only | 6.9 (0.1 to 13.4) |
| one document | Tables kept whole, headers repeated | Tesseract | first five different pages | 8.2 (3.8 to 13.6) |
| one document | Tables kept whole, headers repeated | Docling | first page only | 9.5 (2.3 to 17.5) |
| one document | Tables kept whole, headers repeated | Docling | first five different pages | 12.5 (6.6 to 19.8) |
| one document | Tables kept whole | Tesseract | first page only | 8.1 (0.9 to 14.2) |
| one document | Tables kept whole | Tesseract | first five different pages | 6.7 (1.8 to 12.5) |
| one document | Tables kept whole | Docling | first page only | 11.6 (4.3 to 19.4) |
| one document | Tables kept whole | Docling | first five different pages | 12.2 (5.6 to 19.8) |
| one document | Paragraphs | Tesseract | first page only | 9.3 (2.5 to 15.8) |
| one document | Paragraphs | Tesseract | first five different pages | 6.3 (1.2 to 12.0) |
| one document | Paragraphs | Docling | first page only | 11.6 (4.7 to 19.3) |
| one document | Paragraphs | Docling | first five different pages | 11.1 (4.4 to 19.0) |
| one document | Fixed 600 characters | Tesseract | first page only | 8.3 (3.5 to 13.1) |
| one document | Fixed 600 characters | Tesseract | first five different pages | 2.9 (-0.8 to 6.9) |
| one document | Fixed 600 characters | Docling | first page only | 10.5 (3.4 to 19.2) |
| one document | Fixed 600 characters | Docling | first five different pages | 11.2 (5.2 to 18.2) |
| all 27 documents together | Whole page | Tesseract | first page only | 7.0 (2.8 to 12.0) |
| all 27 documents together | Whole page | Tesseract | first five different pages | 4.7 (1.1 to 9.0) |
| all 27 documents together | Whole page | Docling | first page only | 8.0 (3.1 to 14.3) |
| all 27 documents together | Whole page | Docling | first five different pages | 11.2 (5.5 to 17.7) |
| all 27 documents together | Tables kept whole, headers repeated | Tesseract | first page only | 12.0 (5.9 to 18.7) |
| all 27 documents together | Tables kept whole, headers repeated | Tesseract | first five different pages | 9.2 (3.9 to 15.0) |
| all 27 documents together | Tables kept whole, headers repeated | Docling | first page only | 10.1 (3.5 to 18.3) |
| all 27 documents together | Tables kept whole, headers repeated | Docling | first five different pages | 7.9 (2.0 to 15.4) |
| all 27 documents together | Tables kept whole | Tesseract | first page only | 11.4 (4.8 to 18.3) |
| all 27 documents together | Tables kept whole | Tesseract | first five different pages | 8.8 (3.8 to 14.7) |
| all 27 documents together | Tables kept whole | Docling | first page only | 10.1 (3.0 to 18.5) |
| all 27 documents together | Tables kept whole | Docling | first five different pages | 8.0 (2.1 to 14.6) |
| all 27 documents together | Paragraphs | Tesseract | first page only | 11.3 (5.0 to 17.2) |
| all 27 documents together | Paragraphs | Tesseract | first five different pages | 7.3 (1.7 to 13.3) |
| all 27 documents together | Paragraphs | Docling | first page only | 9.8 (3.0 to 17.9) |
| all 27 documents together | Paragraphs | Docling | first five different pages | 7.1 (0.1 to 14.9) |
| all 27 documents together | Fixed 600 characters | Tesseract | first page only | 6.9 (1.2 to 13.3) |
| all 27 documents together | Fixed 600 characters | Tesseract | first five different pages | 2.9 (-1.2 to 7.9) |
| all 27 documents together | Fixed 600 characters | Docling | first page only | 7.5 (1.3 to 15.6) |
| all 27 documents together | Fixed 600 characters | Docling | first five different pages | 5.5 (-0.0 to 12.5) |

## Whole pages against other splits (Patram)

| Search | Against | Measure | Lead |
|---|---|---|---|
| one document | Tables kept whole, headers repeated | first five different pages | -0.8 (-4.9 to 2.4) |
| one document | Tables kept whole, headers repeated | pages covered by the best five pieces | 3.1 (-1.3 to 7.5) |
| one document | Tables kept whole | first five different pages | 0.7 (-3.8 to 4.1) |
| one document | Tables kept whole | pages covered by the best five pieces | 3.7 (-1.0 to 7.8) |
| one document | Paragraphs | first five different pages | 1.1 (-3.2 to 4.6) |
| one document | Paragraphs | pages covered by the best five pieces | 4.6 (-0.0 to 8.9) |
| one document | Fixed 600 characters | first five different pages | 1.1 (-1.3 to 3.3) |
| one document | Fixed 600 characters | pages covered by the best five pieces | 7.9 (4.2 to 12.2) |
| all 27 documents together | Tables kept whole, headers repeated | first five different pages | 3.2 (-1.5 to 7.9) |
| all 27 documents together | Tables kept whole, headers repeated | pages covered by the best five pieces | 7.1 (1.5 to 12.7) |
| all 27 documents together | Tables kept whole | first five different pages | 3.6 (-1.2 to 8.4) |
| all 27 documents together | Tables kept whole | pages covered by the best five pieces | 6.3 (1.3 to 11.6) |
| all 27 documents together | Paragraphs | first five different pages | 4.8 (-0.6 to 10.5) |
| all 27 documents together | Paragraphs | pages covered by the best five pieces | 7.6 (1.8 to 13.4) |
| all 27 documents together | Fixed 600 characters | first five different pages | 3.4 (-0.9 to 8.0) |
| all 27 documents together | Fixed 600 characters | pages covered by the best five pieces | 4.7 (0.5 to 9.3) |

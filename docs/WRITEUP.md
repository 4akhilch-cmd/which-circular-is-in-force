# Which Circular Is In Force?

**Track 2: Read, then retrieve.** Akhil's Team, Patram Innovision Hackathon, December 2026

## Problem

A compliance officer at a small bank or lender asks, "What is the limit today?" The answer sits in a stack of scanned circulars, and several of them give a different number, because each new circular replaces an older one. Ordinary document search returns whichever page matches the words best. That is often a rule that no longer applies. So the system must read the page correctly, then set aside the versions already replaced on that date.

## Approach

1. **Read.** Patram 1.5-7B reads each page image into Markdown. No text layer or file name is used.
2. **Link.** From Patram's text we take the circular number, its effective date and phrases such as "in supersession of", and build a chain of which circular replaced which.
3. **Filter.** For a question about today, or "as of" an earlier date, circulars not in force on that date are removed.
4. **Retrieve and answer.** Keyword search (BM25) ranks the pages. Patram answers from the best one, or the next if the answer is not there, and cites document and page. After three misses it says "not found".

**The best way we found to use Patram's output:** Markdown, each page kept whole, replaced documents dropped, and Patram answering from one page at a time.

## Finding 1: keep pages whole, and read them with Patram

MMLongBench-Doc, 27 documents (598 pages) searched together. The table shows the average share of a question's needed pages found in the best five results (164 questions).

| Pages split by | Patram 1.5 | Tesseract | Docling |
| --- | ---: | ---: | ---: |
| **Whole page** | **63.6%** | 58.9% | 52.4% |
| Fixed 600 characters | 58.9% | 54.7% | 51.9% |
| Tables kept whole, headers repeated | 56.5% | 49.8% | 47.7% |
| Paragraphs | 56.0% | 50.1% | 47.9% |

With Patram, whole pages beat every smaller split by 4.7 to 7.6 points, and every 95% range is above zero. Smaller pieces often return the same page twice; when each split must return five different pages, the difference could be chance. With whole pages Patram leads Tesseract by 4.7 points (1.1 to 9.0) and Docling by 11.2 (5.5 to 17.7). The gain is on figures and layout, not tables, where Docling found slightly more (72.1% against 69.0%).

Our main run, done earlier, repeated table headers, searched inside each document, and had Patram answer all 208 questions. Patram's readings found 72.5% of needed pages (Tesseract 63.3%, Docling 59.8%) and gave the right citation 44.7% of the time (39.9%, 37.0%). With whole pages, that lead over Tesseract shrinks to 2.7 points, which could be chance. The answer score (ANLS) was 31.1%, against 28.3% for Tesseract (could be chance) and 26.2% for Docling (a 5.0-point lead, 1.6 to 8.8). Answering in small steps (below) gave 31.4%, so that gain does not carry over here.

## Finding 2: a correct reading is not enough without the in-force filter

No public benchmark we found tests replaced documents, so we wrote three sets of fictional circulars. The third is the one to judge us on: 80 new questions on 24 new circulars, scored once with the answer step frozen.

| Third test: answer written by | Search | Correct answers | Outdated answers |
| --- | --- | ---: | ---: |
| **Patram 1.5, in small steps** | **In-force filter** | **83.8%** (74.2 to 90.3) | **4.4%** (1.5 to 12.2) |
| Patram 1.5, in small steps | Plain | 42.5% (32.3 to 53.4) | 55.9% (44.1 to 67.1) |
| Patram 1.5, in small steps | Newest match (best setting) | 71.2% (60.5 to 80.0) | 4.4% (1.5 to 12.2) |
| Patram 1.5, in one step | In-force filter | 68.8% (57.9 to 77.8) | 4.4% (1.5 to 12.2) |
| Simple rules, no model | In-force filter | 45.0% (34.6 to 55.9) | 0.0% (0.0 to 5.3) |
| Tesseract pages, small steps | In-force filter | 53.8% (42.9 to 64.3) | 33.8% (23.7 to 45.7) |

**Small steps** means Patram gets one short question and one page image. If it says "not found", it gets the next page, up to three. For "what changed?" it is asked about the current circular, then about the one it replaced.

**How we got there.** On the first test (120 questions, 40 circulars) a simple rule-based answer step scored 94.2% with the filter and 27.5% without, but only after we fixed problems that test had shown (72.5% before). On a second, unseen test (100 questions, 30 circulars) that step fell to 39.0%, while Patram writing the answer in one step got 66.0% with the filter and 43.0% without. We studied those mistakes, wrote the small steps, froze them, and made the third test. Brackets show the 95% range; outdated answers are counted over questions that have an answer.

**Is linking better than taking the newest matching circular?** Yes, but only for "what changed?". On the third test, with the same small steps, ours got 83.8% and the newest match 71.2% at its best setting (a 12.5-point lead, 5.0 to 21.2; about 7 to 18 if we resample the eight topics instead of the questions). The whole lead comes from "what changed?" (11 of 16 against 0), because the newest match has no link to the older rule. On all other questions the two were level.

**Why the reader matters here.** On one poor scan Tesseract read circular MFCA/2025/CIR/003 as "MFCA202$C R00)" and 10.0% as 100%. Patram read both correctly. If the number is garbled, the replacement link is lost and the filter has nothing to work with. Patram slips too: it read "INR 40 lakh" as "RIR 40 lakhs".

**Output format.** Markdown beat plain OCR text and JSON (94.2%, 74.2% and 50.8% on the first test). Cutting each page in two took twice as long and got 42.5%, against 45.0% for whole pages (third test, simple answer step), which could be chance. HTML took about 85 seconds a page, against 18 for Markdown, so we stopped after 6 of 34 pages and have no score for it.

**Asking in Hindi.** On Hindi and Hinglish versions of the first 120 questions it got 87.5% and 80.8% right (73.3% and 67.5% before the later fixes; 15.0% and 30.0% without our word list). An AI tool wrote these questions.

## Finding 3: real RBI rules, printed as worn scans

RBI often amends a paragraph months before the change takes effect, so today's answer is still the old wording. Our clause tool applies such changes by date. We printed five amendments of 22 December 2026, and the rules they change, as worn scans (170 pages), then checked 78 changed paragraphs.

| Pages read by | Right rule | "Check the original" | Wrong | New words read correctly |
| --- | ---: | ---: | ---: | ---: |
| **Patram 1.5** | **72 of 78** | 5 | 1 | 99.7% |
| Tesseract | 2 of 78 | 72 | 4 | 96.7% |

Eight more paragraphs are left out because our parser cannot apply them; counting them, Patram gets 72 of 86. The answer key comes from the same parser on RBI's own text. We checked it separately against RBI's pages (66 paragraphs by text comparison, 12 by reading the instructions).

## Where it fails

- **About one answer in six is wrong on new questions.** "What changed?" is weakest (11 of 16 right), then Hindi (9 of 12).
- **The simple answer step does not transfer.** It got 39.0% on the second test and 3% to 6% on MMLongBench-Doc. The live demo uses it, on the first test's circulars.
- **Partial amendments.** Both circulars stay in force, so search can pick the older one. Two third-test answers quoted a 2023 rule (9 months, 8%) that a 2026 circular had changed (6 months, 5%).
- **Unfamiliar numbering.** Links are found for RBI-style and ORG/YEAR/CODE/NUMBER references. Others get plain search.
- **Limits of the tests.** All three of our sets are fictional, and an AI tool wrote the second and third. We chose settings on the first. The 27 public documents were chosen within a 600-page limit, which favours shorter ones.

**Next:** amendments inside tables, casual Hindi, rereading the cited page, and a trial with a compliance team.

## Reproduce

`python eval.py` recomputes every score table here on an ordinary computer from the saved Patram outputs. The repository also has a Kaggle notebook for your own documents. Benchmark text is left out because its page states no licence.

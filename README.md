# Which Circular Is In Force?

**Ask a stack of scanned circulars a question and get the rule that applies today, with the page to prove it.**

Regulators replace their own rules all the time. Ordinary document search does not know that, so it happily quotes a limit that was withdrawn two years ago. This project reads each page with **Patram 1.5**, works out which circular replaced which, filters out the ones already replaced on the date you ask about, and answers from the rest.

[**Try the live demo**](https://which-circular-is-in-force.vercel.app) · [**Watch the video (under 3 min)**](https://youtu.be/LsI5ucyCZi8) · [**Two-page write-up**](docs/WRITEUP.pdf) · Patram Innovision Hackathon, Track 2: Read, then retrieve

![A typed question about cash in a village branch: plain search answers INR 8 lakh from a replaced circular, in-force search and Patram answer INR 24 lakh from the current one](docs/demo.png)

## The best way we found to use Patram's output

Read each page into **Markdown**, search it as **one whole page**, **drop replaced documents**, then let **Patram write the answer** and cite the page.

| Choice | What worked best | What we measured |
| --- | --- | --- |
| Output format | Markdown | 94.2% correct, against 74.2% for plain OCR text and 50.8% for JSON (first test, answers picked by simple rules, not by Patram) |
| How to split pages | Keep each page whole | 63.6% of needed pages in the best five results, against 56.0% to 58.9% for smaller pieces, which often repeat a page (public benchmark) |
| Which documents to search | Only those in force | **83.8% correct**, against 71.2% for simply taking the newest match and 42.5% for searching everything (80 new questions, our third test). The gain over newest match is all in "what changed?": 11 of 16 against 0 |
| Who writes the answer | Patram, one page at a time | **83.8%** in small steps, 68.8% in one step, 45.0% with simple rules (third test) |

**Whole pages or cut pages, and HTML.** Cutting each page in two took twice as long and got 42.5%, against 45.0% for whole pages (third test, simple answer step), which could be chance. HTML took about 85 seconds a page, against 18 for Markdown, so we stopped after 6 of 34 pages and have no score for it.

## What Track 2 asks for, and where to find it

| The brief | What we did |
| --- | --- |
| "Compare Markdown, HTML or JSON" | Markdown, JSON and plain text scored; HTML timed only (above) |
| "chunking strategies" | Five ways to split a page, on a public benchmark ([finding 1](#what-we-found)) |
| "whole-page versus cropped parsing" | Whole pages against pages cut in two (above) |
| "retrieval over tables and charts" | Scored by type of evidence ([`results/chunking.md`](results/chunking.md)) |
| "Cite source pages and say 'not found'" | Every answer names its document and page. With Patram answering, all 12 third-test questions with no answer got "not found" (plain search did too). The live demo says "not found" when the page never mentions what you asked about |
| "Indian-language questions over English documents" | Hindi 87.5% and Hinglish 80.8% on the first test ([finding 4](#what-we-found)) |
| "compare with at least one other document-reading approach" | Tesseract and Docling |
| Tested on your own documents | [A Kaggle notebook](notebooks/try_your_own.ipynb) for your PDFs or images |

## What we found

**1. Keep pages whole, and read them with Patram.** On the public benchmark MMLongBench-Doc we searched all 27 documents (598 pages) together with keyword search. The table shows the average share of a question's needed pages found in the best five results, over the 164 questions that have them:

| Pages split by | Patram 1.5 | Tesseract | Docling |
| --- | ---: | ---: | ---: |
| **Whole page** | **63.6%** | 58.9% | 52.4% |
| Fixed 600 characters | 58.9% | 54.7% | 51.9% |
| Tables kept whole | 57.3% | 49.7% | 47.3% |
| Tables kept whole, headers repeated | 56.5% | 49.8% | 47.7% |
| Paragraphs | 56.0% | 50.1% | 47.9% |

- **Whole pages win when you hand over five results.** Patram's lead over its own smaller pieces is 4.7 to 7.6 points, and every 95% range is above zero. Smaller pieces often return the same page twice. If you keep going until you have five different pages, the difference could be chance.
- **Patram beats both other readers.** With whole pages it leads Tesseract by 4.7 points (1.1 to 9.0) and Docling by 11.2 (5.5 to 17.7).
- **The gain is not in tables.** On the 49 table questions Docling found slightly more (72.1% against 69.0%). Patram's biggest leads were on figures and page layout.
- **Inside one document the gap to Tesseract is small** with whole pages: 75.6% against 72.9%, which could be chance. Patram's first result was still better (47.3% against 40.9%).

We ran this comparison last and tuned nothing on it. Every split and range: [`results/chunking.md`](results/chunking.md).

Our main run, done earlier, used "tables kept whole, headers repeated" and searched inside each document. It also had Patram write answers to all 208 questions:

| Pages read by | Needed pages in top 5 | Correct citation | Answer score (ANLS) |
| --- | ---: | ---: | ---: |
| **Patram 1.5** | **72.5%** | **44.7%** | **31.1%** |
| Tesseract | 63.3% | 39.9% | 28.3% |
| Docling | 59.8% | 37.0% | 26.2% |

Patram's lead on needed pages is 9.2 points over Tesseract (95% range 3.4 to 16.0) and 12.7 over Docling (6.2 to 20.5). On answer score its lead is 5.0 points over Docling (1.6 to 8.8); the 2.8 over Tesseract could be chance. We first scored answers together with their page reference, which marked short, right answers as wrong (21.1%, 20.2% and 18.9%). These scores leave the reference out, for all three alike.

Patram's newer way of answering, in small steps over whole pages, scored about the same here (ANLS 31.4%, citation 44.2%), so its gain on our own tests does not carry over to this benchmark.

**2. Good reading is not enough. You also have to drop the rules that no longer apply.** We made three tests from fictional circulars, because we found no public benchmark with replaced documents. The third is the one to judge us on: 80 new questions over 24 new circulars, scored once with the answer step frozen.

| Third test: answer written by | Search | Correct answers | Outdated answers |
| --- | --- | ---: | ---: |
| **Patram 1.5, in small steps** | **In force only** | **83.8%** (74.2 to 90.3) | **4.4%** (1.5 to 12.2) |
| Patram 1.5, in small steps | Plain | 42.5% (32.3 to 53.4) | 55.9% (44.1 to 67.1) |
| Patram 1.5, in small steps | Newest match (best of five settings) | 71.2% (60.5 to 80.0) | 4.4% (1.5 to 12.2) |
| Patram 1.5, in one step | In force only | 68.8% (57.9 to 77.8) | 4.4% (1.5 to 12.2) |
| Simple rules, no model | In force only | 45.0% (34.6 to 55.9) | 0.0% (0.0 to 5.3) |
| Small steps on Tesseract's reading | In force only | 53.8% (42.9 to 64.3) | 33.8% (23.7 to 45.7) |
| Small steps on Tesseract's reading | Plain | 36.2% (26.6 to 47.2) | 58.8% (47.0 to 69.7) |

Patram read the pages in every row but the Tesseract ones, where a misread circular number breaks the replacement links.

"Small steps" means Patram is asked one short question about one page image. If it says "not found", it gets the next page, up to three. For "what changed?" it is asked about the current circular, then about the one it replaced. We wrote this after studying mistakes on the first two tests, then froze it before Patram saw any page of the third. Those two tests can no longer judge it fairly (it gets 95.8% on the first).

The second test had 100 new questions over 30 circulars, also scored once, with our earlier way of answering:

| Second test: answer written by | Search | Correct answers | Outdated answers |
| --- | --- | ---: | ---: |
| **Patram 1.5, in one step** | **In force only** | **66.0%** (56.3 to 74.5) | **2.4%** (0.6 to 8.2) |
| Patram 1.5, in one step | Plain | 43.0% (33.7 to 52.8) | 37.6% (28.1 to 48.3) |
| Simple rule-based step | In force only | 39.0% (30.0 to 48.8) | 4.7% (1.8 to 11.5) |
| Simple rule-based step | Plain | 23.0% (15.8 to 32.2) | 38.8% (29.2 to 49.5) |

Patram read the pages in all four rows. With Tesseract's readings the simple step got 35.0% (in force only).

The first test has 120 questions over 40 circulars and uses the simple answer step:

| First test: pages read by | Search | Correct answers | Outdated answers |
| --- | --- | ---: | ---: |
| **Patram 1.5** | **In force only** | **94.2%** (88.4 to 97.1) | **1.0%** (0.2 to 5.3) |
| Patram 1.5 | Plain | 27.5% (20.3 to 36.1) | 85.3% (77.1 to 90.9) |
| Tesseract | In force only | 35.8% (27.8 to 44.7) | 9.8% (5.4 to 17.1) |
| Tesseract | Plain | 21.7% (15.2 to 29.9) | 61.8% (52.1 to 70.6) |

**Read the 94.2% with care.** We fixed several problems after reading the failures of this same test. Before those fixes it scored 72.5%. That is why we made the other two.

**The 80 questions cover only eight topics, so they are not independent.** Resampling whole topics instead of questions, the lead over plain search is 41 points (about 35 to 47) and over the newest match 12.5 (about 7 to 18). With eight topics these ranges are rough.

Brackets show the 95% range. Outdated answers are counted over the questions that have an answer (68, 85 and 102).

**Is linking better than taking the newest matching circular?** Yes, but only for "what changed?". On the third test, with the same small steps, ours got 83.8% and the newest match 71.2% at its best setting (a 12.5-point lead, 5.0 to 21.2). The whole lead comes from "what changed?" (11 of 16 against 0), because the newest match has no link to the older rule. On all other questions the two were level. The first two tests, with the simple answer step, showed the same (75.0% against 94.2%, 35.0% against 39.0%). See [`results/third.md`](results/third.md), [`results/newest.md`](results/newest.md) and [`results/unseen.md`](results/unseen.md).

**3. It also works on real RBI rules, printed as worn scans.** On 22 December 2026 RBI published five amendments that start later, so the old wording still applies today. We printed them, and the rules they change, as worn scans (170 pages) and checked 78 changed paragraphs:

| Pages read by | Right rule | "Check the original" | Wrong | New words read correctly |
| --- | ---: | ---: | ---: | ---: |
| **Patram 1.5** | **72 of 78** | 5 | 1 | 99.7% |
| Tesseract | 2 of 78 | 72 | 4 | 96.7% |

Eight more paragraphs are left out because our parser cannot apply them. Counting them, Patram gets 72 of 86. The parser needs exact paragraph numbers and dates, so a few misread characters cost Tesseract a lot. The answer key comes from the same parser on RBI's own text. A separate text comparison with RBI's pages found the 66 new paragraphs in the answer key to match, apart from captions, list letters and layout. The other 12 were read against RBI's instructions.

**4. You can ask in Hindi.** Two new versions of the first 120 questions, one in Hindi and one in Hinglish (Hindi typed in English letters), over the same English circulars, with the in-force filter on:

| Asked in | Correct answers | Without our Hindi step |
| --- | ---: | ---: |
| Original wording | 94.2% | |
| Hindi | **87.5%** | 15.0% |
| Hinglish | **80.8%** | 30.0% |

A word list and a sound match turn the question into English search words, with no extra model. The questions were written with an AI tool that did not see the code. On their first run they scored 73.3% and 67.5%; the rest came from later fixes to the answer step. No translator has checked them.

Every number, with ranges: [`results/mmlongbench.md`](results/mmlongbench.md) and [`results/eval_results.md`](results/eval_results.md). Hindi: [`results/hindi.md`](results/hindi.md). RBI: [`results/rbi_scans.md`](results/rbi_scans.md).

## Check our numbers

No GPU, no keys, about three minutes on a laptop with Python 3.11 or newer:

```bash
pip install -e ".[dev]"
python eval.py
```

This recomputes every table above from the saved Patram, Tesseract and Docling outputs in `cache/`. The benchmark's own questions and pages are not included, because its dataset page states no licence. For that reason ANLS is averaged from saved per-question scores, while page finding and citations are recomputed from the saved page lists.

To run the whole benchmark again from the page images, run `pip install transformers==4.57.6 pypdfium2 pytesseract`, then `scripts/kaggle_mmlongbench.py`, on a Kaggle T4 x2 machine (a little over two hours). Newer versions of `transformers` could not load Patram 1.5 when we tried.

## Try your own documents

Open [`notebooks/try_your_own.ipynb`](notebooks/try_your_own.ipynb) in Kaggle, choose GPU T4 x2, turn Internet on, add your Hugging Face token as a secret called `HF_TOKEN` (your account needs access to Patram 1.5), and point `DOCS_FOLDER` at a folder of PDFs or images.

With your own GPU:

```bash
pip install -e ".[patram,pdf]"
inforce ingest path/to/documents/
inforce ask "What is the current per-transaction limit?"
inforce ask "What was the limit?" --as-of 2023-06-01
```

If your documents never mention replacing one another, it uses plain search and tells you so.

## How it works

1. **Read.** Patram 1.5-7B turns each page image into Markdown. We also tested its OCR and JSON outputs, and pages cut in two.
2. **Link.** Circular numbers, effective dates and phrases like "in supersession of" are picked out of Patram's text, never from file names.
3. **Filter.** Anything not in force on the date you ask about is removed.
4. **Answer.** Keyword search ranks the pages. Patram looks at the best one, then the next if the answer is not there, and names the document and page. After three misses it says "not found".

There is also `inforce clause`, for amendments that change a single paragraph from a future date. It shows the wording in force on any day and flags instructions it could not apply with "check the original".

## Where it still fails

- **About one answer in six is wrong on new questions.** "What changed?" is weakest (11 of 16 right on the third test), then Hindi (9 of 12).
- **The simple answer step does not transfer.** It got 39.0% on the second test and about 3% to 6% on MMLongBench-Doc. The live demo uses it, on the first test's circulars. Under that answer it also shows what Patram itself said, replayed from its recorded replies to that test's 120 questions (95.8% right there, but the step was written after seeing that test). A question about a rule or date we did not record gets the simple answer only.
- **An amendment that changes part of a circular.** Both circulars stay in force, so search can pick the older one. On the third test Patram read the 2026 change correctly (6 months, 5%), but two answers quoted the 2023 circular it changed (9 months, 8%). `inforce clause` handles such changes for RBI-style paragraphs; it is not joined to question answering yet.
- **Refusing in the live demo.** It checks every subject word of an English question. For Hindi it only knows a few common ones, such as interest, minors and home loans, so other Hindi questions the circulars never cover can still get an answer.
- **Misread currency.** Patram sometimes reads "INR" as "RIR". The demo includes one of these, labelled.
- **All three of our tests are fictional.** An AI tool wrote the second and third. We chose settings and made fixes on the first, and studied mistakes on the second.
- **The public test is a sample.** The 27 documents were picked within a 600-page limit, which favours shorter ones.
- **Very casual wording.** The live demo matches everyday English to the rule names on the pages with a short word list we wrote ("village branch" for "rural branch") and shows what it understood. Hindi and Hinglish do not have this yet: "ek baar me kitna bhej sakte hain" (how much can I send in one go) finds nothing. Naming the limit works.
- **Unusual numbering.** Replacements are found for RBI-style and `ORG/YEAR/CODE/NUMBER` references. Other styles fall back to plain search.

## Licences and tools

Code is MIT ([`LICENSE`](LICENSE)). Model and data terms are in [`DATA_LICENSES.md`](DATA_LICENSES.md). Built with the help of Claude Code and Google Antigravity.

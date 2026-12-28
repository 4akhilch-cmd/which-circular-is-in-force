window.INFORCE_DEMO_DATA = {
  "meta": {
    "simulated_cache": false,
    "cache_warning": "",
    "corpus_meta": {
      "synthetic": true,
      "regulator": "Meridian Financial & Credit Authority (MFCA - Fictional)",
      "seed": 42,
      "num_chains": 12,
      "num_circulars": 40,
      "num_pages": 68,
      "num_questions": 120
    },
    "top_k": 5,
    "has_patram_answers": false
  },
  "reader": "patram_markdown",
  "chunker": "page",
  "headline_metrics": [
    {
      "reader": "patram_markdown",
      "chunker": "page",
      "status_filter": true,
      "label": "Patram 1.5 (Markdown) - In-force search",
      "answer_acc": {
        "rate": 94.2,
        "ci_low": 88.4,
        "ci_high": 97.1,
        "successes": 113,
        "total": 120
      },
      "stale_rate": {
        "rate": 1.0,
        "ci_low": 0.2,
        "ci_high": 5.3,
        "successes": 1,
        "total": 102
      },
      "citation_acc": {
        "rate": 99.2,
        "ci_low": 95.4,
        "ci_high": 99.9,
        "successes": 119,
        "total": 120
      },
      "wrong_rate": {
        "rate": 5.8,
        "ci_low": 2.9,
        "ci_high": 11.6,
        "successes": 7,
        "total": 120
      }
    },
    {
      "reader": "patram_markdown",
      "chunker": "page",
      "status_filter": false,
      "label": "Patram 1.5 (Markdown) - Plain search",
      "answer_acc": {
        "rate": 27.5,
        "ci_low": 20.3,
        "ci_high": 36.1,
        "successes": 33,
        "total": 120
      },
      "stale_rate": {
        "rate": 85.3,
        "ci_low": 77.1,
        "ci_high": 90.9,
        "successes": 87,
        "total": 102
      },
      "citation_acc": {
        "rate": 26.7,
        "ci_low": 19.6,
        "ci_high": 35.2,
        "successes": 32,
        "total": 120
      },
      "wrong_rate": {
        "rate": 72.5,
        "ci_low": 63.9,
        "ci_high": 79.7,
        "successes": 87,
        "total": 120
      }
    },
    {
      "reader": "tesseract",
      "chunker": "page",
      "status_filter": true,
      "label": "Tesseract OCR - In-force search",
      "answer_acc": {
        "rate": 35.8,
        "ci_low": 27.8,
        "ci_high": 44.7,
        "successes": 43,
        "total": 120
      },
      "stale_rate": {
        "rate": 9.8,
        "ci_low": 5.4,
        "ci_high": 17.1,
        "successes": 10,
        "total": 102
      },
      "citation_acc": {
        "rate": 63.3,
        "ci_low": 54.4,
        "ci_high": 71.4,
        "successes": 76,
        "total": 120
      },
      "wrong_rate": {
        "rate": 64.2,
        "ci_low": 55.3,
        "ci_high": 72.2,
        "successes": 77,
        "total": 120
      }
    },
    {
      "reader": "tesseract",
      "chunker": "page",
      "status_filter": false,
      "label": "Tesseract OCR - Plain search",
      "answer_acc": {
        "rate": 21.7,
        "ci_low": 15.2,
        "ci_high": 29.9,
        "successes": 26,
        "total": 120
      },
      "stale_rate": {
        "rate": 61.8,
        "ci_low": 52.1,
        "ci_high": 70.6,
        "successes": 63,
        "total": 102
      },
      "citation_acc": {
        "rate": 33.3,
        "ci_low": 25.5,
        "ci_high": 42.2,
        "successes": 40,
        "total": 120
      },
      "wrong_rate": {
        "rate": 78.3,
        "ci_low": 70.1,
        "ci_high": 84.8,
        "successes": 94,
        "total": 120
      }
    }
  ],
  "public_benchmark": {
    "benchmark": "mmlongbench",
    "n_questions": 208,
    "n_docs": 27,
    "chunker": "element",
    "scope": "per_doc",
    "answerer": "patram_vlm",
    "finding": "Patram finds more of the needed pages in its top 5 than Tesseract, by 9.2 points (95% range 3.4 to 16.0). The answer-score gap (2.8 points) is too small to count.",
    "rows": [
      {
        "reader": "patram_markdown",
        "label": "Patram 1.5",
        "recall_at_5": 72.5,
        "citation_correctness": 44.7,
        "anls": 31.1
      },
      {
        "reader": "tesseract",
        "label": "Tesseract",
        "recall_at_5": 63.3,
        "citation_correctness": 39.9,
        "anls": 28.3
      },
      {
        "reader": "docling",
        "label": "Docling",
        "recall_at_5": 59.8,
        "citation_correctness": 37.0,
        "anls": 26.2
      }
    ]
  },
  "examples": [
    {
      "question_id": "Q002_current",
      "question": "What is the mandatory micro-enterprise sub-target allocation ratio?",
      "qtype": "current",
      "as_of": null,
      "gold_answer": "10.0%",
      "degradation_tier": "hard",
      "plain_search": {
        "answer": "7.5%",
        "citation": "[MFCA/2021/CIR/001, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "Additionally, entities must maintain the Micro-Enterprise Sub-Target Allocation: 7.5%."
      },
      "inforce_system": {
        "answer": "10.0%",
        "citation": "[MFCA/2025/CIR/003, p. 1] [MFCA/2023/CIR/002, p. 1]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": "8.5%",
        "replaced_citation": "[MFCA/2023/CIR/002, p. 1]",
        "evidence": "Additionally, entities must maintain the Micro-Enterprise Sub-Target Allocation: 10.0%.",
        "image": "assets/MFCA_2025_CIR_003_p1.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\n# MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\n\nCircular No.: MFCA/2025/CIR/003\nEffective Date: 2025-02-01\nSubject: Priority Sector Micro-Enterprise Lending Framework\nSupersession / Modification: Issued in supersession of MFCA/2023/CIR/002 dated 2023-05-18.\n\n## 1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: RIR 40 lakhs.\nAdditionally, entities must maintain the Micro-Enterprise Sub-Target Allocation: 10.0%.\n\n## 2. Transition and Supervisory Review\n\nThis directive updates prior supervisory benchmarks for priority sector micro-enterprise lending framework. Regulated entities must reconcile internal policy manuals, board risk dashboards, and quarterly statutory attestations packs prior to the next supervisory inspection cycle.\nAuditors shall verify documentary evidence of compliance across branches, digital channels, and third-party service partners as detailed on Page 2.\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 1 of 2",
        "tesseract": "MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\nCwrcuter No MFCA202$C R00)\n\nEttectve Date 20280201 :\n\nSubsect Prorty Sector Micro Enterprise Lending Framework\n\nSupersession Modification issued in supersession of MFCA202)-C ROC? dated\n2023-05-15.\n\n1 Core Reguistory Mandate\n\nAll reguiated enttes shall Compty awh he Ponty Sector Macro | nterprse\n\nLending Cap @iR 40 teat\n\nAddbonally enttes musi mantan the Mecro f nterprse Sub Target\n\nAftocaton 100%\n\n2 Transition and Supervisory Review\n\nThes Grectwe updates pron supervsory Demchenertts for pnonty sector mcr\n\nenterprse lending tarewort Registed enttes musi reconcile ntemal\n\npokcy manuel board ma Gawmoerds and quarterty ststAory sfiestieton\n\nPCRS PRO Ib The next supe SOrY HSPECRON Cy \\\n\nAuditory shall venty documentary evden e of COmMphance @C1OSs branctes\n\nagit Channets and Purd party vennce partners as deteted on Page 2"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/001",
          "issue_date": "2021-04-10",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2023/CIR/002",
          "issue_date": "2023-05-15",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2025/CIR/003",
          "issue_date": "2025-02-01",
          "status": "current"
        }
      ]
    },
    {
      "question_id": "Q003_current",
      "question": "What is the collateral margin for Tier 2 micro-enterprise loans?",
      "qtype": "current",
      "as_of": null,
      "gold_answer": "15%",
      "degradation_tier": "hard",
      "plain_search": {
        "answer": "10%",
        "citation": "[MFCA/2021/CIR/001, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "| Tier 2 | INR 5 lakh to INR 20 lakh | 10% |"
      },
      "inforce_system": {
        "answer": "15%",
        "citation": "[MFCA/2025/CIR/003, p. 2] [MFCA/2023/CIR/002, p. 2]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": "12%",
        "replaced_citation": "[MFCA/2023/CIR/002, p. 2]",
        "evidence": "| Tier 2 | INR 5 lakh to INR 20 lakh | 15% |",
        "image": "assets/MFCA_2025_CIR_003_p2.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\nPriority Sector Micro-Enterprise Lending Framework (Continued — SYNTHETIC)\nCircular No.: MFCA/2025/CIR/003\nEffective Date: 2025-02-01\n\nMicro-Enterprise Collateral Margin Schedule\n\n| Tier | Loan Exposure | Collateral Margin |\n|---|---|---|\n| Tier 1 | Up to INR 5 lakh | 8% |\n| Tier 2 | INR 5 lakh to INR 20 lakh | 15% |\n| Tier 3 | Above INR 20 lakh | 22% |\n\n3. Reporting and Governance Annex\n\nQuarterly returns referencing the schedule above shall be signed by the Chief Compliance Officer and archived for five years for synthetic benchmark verification.\n\nSYNTHETIC FICTIONAL MFCA\n\nSYNTHETIC | Member Financial & Credit Authority (Fictional) | Page 2 of 2",
        "tesseract": "Priority Sector Micro-Enterprise Lending Framework (Continued — SYNTHETIC)\nCircular Mo. MFCA2026/°CR009.\n\nEffective Date 2028.02.01\nMicro-Enterprise Collateral Margin Schedule\n\nTet Up © PR 5 eh ~\nTeer 2 PS aah D BR FO leah ss\nTer 3 Above B1R 20 \\aah 2”\n3 Reporting and Governance Annei\n\nQuattery rete referencing De uhetuae above vial be wgned by Pe (het\nCompnance Ofc er and aectwred tot tve years tor synthetic Denctirnart\n\nvont ator 5"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/001",
          "issue_date": "2021-04-10",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2023/CIR/002",
          "issue_date": "2023-05-15",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2025/CIR/003",
          "issue_date": "2025-02-01",
          "status": "current"
        }
      ]
    },
    {
      "question_id": "Q008_current",
      "question": "What is the digital wallet per-transaction limit for full-KYC accounts?",
      "qtype": "current",
      "as_of": null,
      "gold_answer": "INR 75,000",
      "degradation_tier": "medium",
      "plain_search": {
        "answer": "INR 20,000",
        "citation": "[MFCA/2021/CIR/004, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "All regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 20,000."
      },
      "inforce_system": {
        "answer": "INR 75,000",
        "citation": "[MFCA/2025/CIR/007, p. 1] [MFCA/2024/CIR/006, p. 1]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": "INR 50,000",
        "replaced_citation": "[MFCA/2024/CIR/006, p. 1]",
        "evidence": "All regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 75,000.",
        "image": "assets/MFCA_2025_CIR_007_p1.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\n# MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\n\nCircular No.: MFCA/2025/CIR/007\nEffective Date: 2025-06-10\nSubject: Digital Wallet Transaction and KYC Limit Norms\nSupersession / Modification: Issued in supersession of MFCA/2024/CIR/006 dated 2024-03-20.\n\n## 1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 75,000.\nAdditionally, entities must maintain the Digital Wallet Monthly Aggregate Limit: INR 4,00,000.\n\n## 2. Transition and Supervisory Review\n\nThis directive updates prior supervisory benchmarks for digital wallet transaction and kyc limit norms. Regulated entities must reconcile internal policy manuals, board risk dashboards, and quarterly statutory attestation packs prior to the next supervisory inspection cycle.\nAuditors shall verify documentary evidence of compliance across branches, digital channels, and third-party service partners as detailed on Page 2.\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 1 of 2",
        "tesseract": "MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\nCircular No.: MFCA/2025/CIR/007\n\nEffective Date: 2025-06-10\n\nSubject: Digital Wallet Transaction and KYC Limit Norms\n\nSupersession / Modification: Issued in supersession of MFCA/2024/CIR/006 dated\n2024-03-20.\n\n1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Digital Wallet Per-Transaction\n\nLimit INR 75,000.\n\nAdditionally, entities must maintain the Digital Wallet Monthly Aggregate\n\nLimit: INR 4,00,000.\n\n2. Transition and Supervisory Review\n\nThis directive updates prior supervisory benchmarks for digital wallet\n\ntransaction and kyc limit norms. Regulated entities must reconcile intemal\n\npolicy manuals, board risk dashboards, and quarterly statutory attestation\n\npacks prior to the next supervisory inspection cycle\n\nAuditors shall verify documentary evidence of compliance across branches,\n\ndigital channels, and third-party service partners as detailed on Page 2\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 1 of 2"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/004",
          "issue_date": "2021-06-01",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2022/CIR/005",
          "issue_date": "2022-09-12",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2024/CIR/006",
          "issue_date": "2024-03-20",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2025/CIR/007",
          "issue_date": "2025-06-10",
          "status": "current"
        }
      ]
    },
    {
      "question_id": "Q004_as_of",
      "question": "As of 2022-04-27, what is the priority sector micro-enterprise lending cap per borrower?",
      "qtype": "as_of_date",
      "as_of": "2022-04-27",
      "gold_answer": "INR 15 lakh",
      "degradation_tier": "hard",
      "plain_search": {
        "answer": "INR 25 lakh",
        "citation": "[MFCA/2023/CIR/002, p. 1] [MFCA/2021/CIR/001, p. 1]",
        "status": "not_yet_effective",
        "is_stale": true,
        "is_correct": false,
        "evidence": "All regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: INR 25 lakh."
      },
      "inforce_system": {
        "answer": "INR 15 lakh",
        "citation": "[MFCA/2021/CIR/001, p. 1]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": null,
        "replaced_citation": null,
        "evidence": "All regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: INR 15 lakh.",
        "image": "assets/MFCA_2021_CIR_001_p1.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\n# MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\n\nCircular No.: MFCA/2021/CIR/001\nEffective Date: 2021-04-10\nSubject: Priority Sector Micro-Enterprise Lending Framework\nStatus: Master circular issued under MFCA Regulatory Framework.\n\n## 1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: INR 15 lakh.\nAdditionally, entities must maintain the Micro-Enterprise Sub-Target Allocation: 7.5%.\n\n### Micro-Enterprise Collateral Margin Schedule\n\n| Tier | Loan Exposure | Collateral Margin |\n|---|---|---|\n| Tier 1 | Up to INR 5 lakh | 5% |\n| Tier 2 | INR 5 lakh to INR 20 lakh | 10% |\n| Tier 3 | Above INR 20 lakh | 15% |\n\nCompliance officers must log internal adherence within 30 calendar days.\n\nSYNTHETIC (Meridian Financial & Credit Authority (Fictional)) Page 1 of 1",
        "tesseract": "MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) —. SYNTHETIC\nCwcuter No MFCA2021/C R001\nEftective Date 20210410 :\nSubject Prorty Sector Micro £nterprise Lending Framework\nStats Mavis Ore utar sued under MCA Regutatory | ramewort\n1 Core Regulatory Mandate\nAl eeguiated enttes shull Compty awh fhe Pronty Sector Mecro t nterpme\nLending Cap B4R 15 tanh\nAddbonaity enthes mus! mantan the Macro fF nterpme Sub Target\nAltocaton 75%\nMicro-Enterprise Cotiateral Margin Schedule\nTer t Up © PR 5 ean “s\nTer? BAR 5 lath w BIR 20 aah low\n— >\nTer 3 Above BUR 20 \\aan ss\nComphance fbcery must log intemal adherence wilten 30 Catenda days ‘."
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/001",
          "issue_date": "2021-04-10",
          "status": "current"
        },
        {
          "circular_no": "MFCA/2023/CIR/002",
          "issue_date": "2023-05-15",
          "status": "not_yet_effective"
        },
        {
          "circular_no": "MFCA/2025/CIR/003",
          "issue_date": "2025-02-01",
          "status": "not_yet_effective"
        }
      ]
    },
    {
      "question_id": "Q005_as_of",
      "question": "As of 2024-03-24, what is the collateral margin for Tier 2 micro-enterprise loans?",
      "qtype": "as_of_date",
      "as_of": "2024-03-24",
      "gold_answer": "12%",
      "degradation_tier": "medium",
      "plain_search": {
        "answer": "10%",
        "citation": "[MFCA/2021/CIR/001, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "| Tier 2 | INR 5 lakh to INR 20 lakh | 10% |"
      },
      "inforce_system": {
        "answer": "12%",
        "citation": "[MFCA/2023/CIR/002, p. 2] [MFCA/2021/CIR/001, p. 1]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": "10%",
        "replaced_citation": "[MFCA/2021/CIR/001, p. 1]",
        "evidence": "| Tier 2 | INR 5 lakh to INR 20 lakh | 12% |",
        "image": "assets/MFCA_2023_CIR_002_p2.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\n# Priority Sector Micro-Enterprise Lending Framework (Continued — SYNTHETIC)\n\nCircular No.: MFCA/2023/CIR/002\nEffective Date: 2023-05-15\n\n## Micro-Enterprise Collateral Margin Schedule\n\n| Tier | Loan Exposure | Collateral Margin |\n|---|---|---|\n| Tier 1 | Up to INR 5 lakh | 6% |\n| Tier 2 | INR 5 lakh to INR 20 lakh | 12% |\n| Tier 3 | Above INR 20 lakh | 18% |\n\n## 3. Reporting and Governance Annex\n\nQuarterly returns referencing the schedule above shall be signed by the Chief Compliance Officer and archived for five years for synthetic benchmark verification.\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 2 of 2",
        "tesseract": "Priority Sector Micro-Enterprise Lending Framework (Continued — SYNTHETIC)\n\nCircular No.: MFCA/2023/CIR/002\n\nEffective Date: 2023-05-15\n\nMicro-Enterprise Collateral Margin Schedule\n\n| Tier | Loan Exposure Collateral Margin\nTier 1 Up to INR 5 lakh 6%\nTier 2 INR 5 lakh to INR 20 lakh 12%\n\n| Tier3 ee a | Above INR 20 lakh 18% |\n\n3. Reporting and Governance Annex\n\nQuarterly retums referencing the schedule above shall be signed by the Chief\n\nCompliance Officer and archived for five years for synthetic benchmark\n\nverification\n\nSYNTHET Meridian Financial & Credit Authority (Fictional) | Page 2 of 2"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/001",
          "issue_date": "2021-04-10",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2023/CIR/002",
          "issue_date": "2023-05-15",
          "status": "current"
        },
        {
          "circular_no": "MFCA/2025/CIR/003",
          "issue_date": "2025-02-01",
          "status": "not_yet_effective"
        }
      ]
    },
    {
      "question_id": "Q007_changed",
      "question": "What changed for Tier 2 in the micro-enterprise collateral margin schedule?",
      "qtype": "what_changed",
      "as_of": null,
      "gold_answer": "15%",
      "degradation_tier": "hard",
      "plain_search": {
        "answer": "10%",
        "citation": "[MFCA/2021/CIR/001, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "| Tier 2 | INR 5 lakh to INR 20 lakh | 10% |"
      },
      "inforce_system": {
        "answer": "15% (replaced 12%)",
        "citation": "[MFCA/2025/CIR/003, p. 2] [MFCA/2023/CIR/002, p. 2]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": "12%",
        "replaced_citation": "[MFCA/2023/CIR/002, p. 2]",
        "evidence": "| Tier 2 | INR 5 lakh to INR 20 lakh | 15% |",
        "image": "assets/MFCA_2025_CIR_003_p2.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\nPriority Sector Micro-Enterprise Lending Framework (Continued — SYNTHETIC)\nCircular No.: MFCA/2025/CIR/003\nEffective Date: 2025-02-01\n\nMicro-Enterprise Collateral Margin Schedule\n\n| Tier | Loan Exposure | Collateral Margin |\n|---|---|---|\n| Tier 1 | Up to INR 5 lakh | 8% |\n| Tier 2 | INR 5 lakh to INR 20 lakh | 15% |\n| Tier 3 | Above INR 20 lakh | 22% |\n\n3. Reporting and Governance Annex\n\nQuarterly returns referencing the schedule above shall be signed by the Chief Compliance Officer and archived for five years for synthetic benchmark verification.\n\nSYNTHETIC FICTIONAL MFCA\n\nSYNTHETIC | Member Financial & Credit Authority (Fictional) | Page 2 of 2",
        "tesseract": "Priority Sector Micro-Enterprise Lending Framework (Continued — SYNTHETIC)\nCircular Mo. MFCA2026/°CR009.\n\nEffective Date 2028.02.01\nMicro-Enterprise Collateral Margin Schedule\n\nTet Up © PR 5 eh ~\nTeer 2 PS aah D BR FO leah ss\nTer 3 Above B1R 20 \\aah 2”\n3 Reporting and Governance Annei\n\nQuattery rete referencing De uhetuae above vial be wgned by Pe (het\nCompnance Ofc er and aectwred tot tve years tor synthetic Denctirnart\n\nvont ator 5"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/001",
          "issue_date": "2021-04-10",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2023/CIR/002",
          "issue_date": "2023-05-15",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2025/CIR/003",
          "issue_date": "2025-02-01",
          "status": "current"
        }
      ]
    },
    {
      "question_id": "Q013_changed",
      "question": "What changed for the digital wallet per-transaction limit in the latest circular?",
      "qtype": "what_changed",
      "as_of": null,
      "gold_answer": "INR 75,000",
      "degradation_tier": "medium",
      "plain_search": {
        "answer": "INR 35,000 (replaced INR 20,000)",
        "citation": "[MFCA/2022/CIR/005, p. 1] [MFCA/2021/CIR/004, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "All regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 35,000."
      },
      "inforce_system": {
        "answer": "INR 75,000 (replaced INR 50,000)",
        "citation": "[MFCA/2025/CIR/007, p. 1] [MFCA/2024/CIR/006, p. 1]",
        "status": "current",
        "is_correct": true,
        "is_wrong": false,
        "error_note": "",
        "replaced_value": "INR 50,000",
        "replaced_citation": "[MFCA/2024/CIR/006, p. 1]",
        "evidence": "All regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 75,000.",
        "image": "assets/MFCA_2025_CIR_007_p1.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\n# MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\n\nCircular No.: MFCA/2025/CIR/007\nEffective Date: 2025-06-10\nSubject: Digital Wallet Transaction and KYC Limit Norms\nSupersession / Modification: Issued in supersession of MFCA/2024/CIR/006 dated 2024-03-20.\n\n## 1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Digital Wallet Per-Transaction Limit: INR 75,000.\nAdditionally, entities must maintain the Digital Wallet Monthly Aggregate Limit: INR 4,00,000.\n\n## 2. Transition and Supervisory Review\n\nThis directive updates prior supervisory benchmarks for digital wallet transaction and kyc limit norms. Regulated entities must reconcile internal policy manuals, board risk dashboards, and quarterly statutory attestation packs prior to the next supervisory inspection cycle.\nAuditors shall verify documentary evidence of compliance across branches, digital channels, and third-party service partners as detailed on Page 2.\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 1 of 2",
        "tesseract": "MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\nCircular No.: MFCA/2025/CIR/007\n\nEffective Date: 2025-06-10\n\nSubject: Digital Wallet Transaction and KYC Limit Norms\n\nSupersession / Modification: Issued in supersession of MFCA/2024/CIR/006 dated\n2024-03-20.\n\n1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Digital Wallet Per-Transaction\n\nLimit INR 75,000.\n\nAdditionally, entities must maintain the Digital Wallet Monthly Aggregate\n\nLimit: INR 4,00,000.\n\n2. Transition and Supervisory Review\n\nThis directive updates prior supervisory benchmarks for digital wallet\n\ntransaction and kyc limit norms. Regulated entities must reconcile intemal\n\npolicy manuals, board risk dashboards, and quarterly statutory attestation\n\npacks prior to the next supervisory inspection cycle\n\nAuditors shall verify documentary evidence of compliance across branches,\n\ndigital channels, and third-party service partners as detailed on Page 2\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 1 of 2"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/004",
          "issue_date": "2021-06-01",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2022/CIR/005",
          "issue_date": "2022-09-12",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2024/CIR/006",
          "issue_date": "2024-03-20",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2025/CIR/007",
          "issue_date": "2025-06-10",
          "status": "current"
        }
      ]
    },
    {
      "question_id": "Q001_current",
      "question": "What is the priority sector micro-enterprise lending cap per borrower?",
      "qtype": "current",
      "as_of": null,
      "gold_answer": "INR 40 lakh",
      "degradation_tier": "hard",
      "plain_search": {
        "answer": "INR 25 lakh",
        "citation": "[MFCA/2023/CIR/002, p. 1] [MFCA/2021/CIR/001, p. 1]",
        "status": "superseded",
        "is_stale": true,
        "is_correct": false,
        "evidence": "All regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: INR 25 lakh."
      },
      "inforce_system": {
        "answer": "RIR 40 lakhs",
        "citation": "[MFCA/2025/CIR/003, p. 1] [MFCA/2023/CIR/002, p. 1]",
        "status": "current",
        "is_correct": false,
        "is_wrong": true,
        "error_note": "Right circular (MFCA/2025/CIR/003), wrong extracted value: got 'RIR 40 lakhs' instead of 'INR 40 lakh' (scan noise on poor-quality scan).",
        "replaced_value": "INR 25 lakh",
        "replaced_citation": "[MFCA/2023/CIR/002, p. 1]",
        "evidence": "All regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: RIR 40 lakhs.",
        "image": "assets/MFCA_2025_CIR_003_p1.png"
      },
      "page_reads": {
        "patram": "SYNTHETIC DOCUMENT — FICTIONAL REGULATOR (MFCA) — FOR BENCHMARKING ONLY\n\n# MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\n\nCircular No.: MFCA/2025/CIR/003\nEffective Date: 2025-02-01\nSubject: Priority Sector Micro-Enterprise Lending Framework\nSupersession / Modification: Issued in supersession of MFCA/2023/CIR/002 dated 2023-05-18.\n\n## 1. Core Regulatory Mandate\n\nAll regulated entities shall comply with the Priority Sector Micro-Enterprise Lending Cap: RIR 40 lakhs.\nAdditionally, entities must maintain the Micro-Enterprise Sub-Target Allocation: 10.0%.\n\n## 2. Transition and Supervisory Review\n\nThis directive updates prior supervisory benchmarks for priority sector micro-enterprise lending framework. Regulated entities must reconcile internal policy manuals, board risk dashboards, and quarterly statutory attestations packs prior to the next supervisory inspection cycle.\nAuditors shall verify documentary evidence of compliance across branches, digital channels, and third-party service partners as detailed on Page 2.\n\nSYNTHETIC | Meridian Financial & Credit Authority (Fictional) | Page 1 of 2",
        "tesseract": "MERIDIAN FINANCIAL & CREDIT AUTHORITY (MFCA) — SYNTHETIC\nCwrcuter No MFCA202$C R00)\n\nEttectve Date 20280201 :\n\nSubsect Prorty Sector Micro Enterprise Lending Framework\n\nSupersession Modification issued in supersession of MFCA202)-C ROC? dated\n2023-05-15.\n\n1 Core Reguistory Mandate\n\nAll reguiated enttes shall Compty awh he Ponty Sector Macro | nterprse\n\nLending Cap @iR 40 teat\n\nAddbonally enttes musi mantan the Mecro f nterprse Sub Target\n\nAftocaton 100%\n\n2 Transition and Supervisory Review\n\nThes Grectwe updates pron supervsory Demchenertts for pnonty sector mcr\n\nenterprse lending tarewort Registed enttes musi reconcile ntemal\n\npokcy manuel board ma Gawmoerds and quarterty ststAory sfiestieton\n\nPCRS PRO Ib The next supe SOrY HSPECRON Cy \\\n\nAuditory shall venty documentary evden e of COmMphance @C1OSs branctes\n\nagit Channets and Purd party vennce partners as deteted on Page 2"
      },
      "chain": [
        {
          "circular_no": "MFCA/2021/CIR/001",
          "issue_date": "2021-04-10",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2023/CIR/002",
          "issue_date": "2023-05-15",
          "status": "superseded"
        },
        {
          "circular_no": "MFCA/2025/CIR/003",
          "issue_date": "2025-02-01",
          "status": "current"
        }
      ]
    }
  ]
};

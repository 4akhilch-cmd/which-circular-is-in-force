"""Fictional MFCA regulatory chains for the deterministic synthetic benchmark.

Every circular belongs to the invented Meridian Financial & Credit Authority (MFCA)
and contains zero real regulator names, logos, or personal/financial data.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VersionSpec:
    """One circular version inside a supersession chain."""

    circular_no: str
    issue_date: str  # YYYY-MM-DD
    relation: str  # "initial", "supersedes", or "amends"
    primary_value: str
    secondary_value: str
    tier1_value: str
    tier2_value: str
    tier3_value: str
    multi_page: bool


@dataclass(frozen=True)
class ChainSpec:
    """Blueprint for one synthetic regulatory topic and its supersession lineage."""

    chain_id: str
    subject: str
    primary_label: str
    primary_question: str
    secondary_label: str
    secondary_question: str
    table_title: str
    tier_col: str
    threshold_col: str
    value_col: str
    tier_rows: tuple[tuple[str, str], tuple[str, str], tuple[str, str]]
    tier2_question: str
    hindi_primary_question: str
    hindi_secondary_question: str
    versions: tuple[VersionSpec, ...]


CHAIN_SPECS: tuple[ChainSpec, ...] = (
    ChainSpec(
        chain_id="chain_01_micro_lending",
        subject="Priority Sector Micro-Enterprise Lending Framework",
        primary_label="Priority Sector Micro-Enterprise Lending Cap",
        primary_question="What is the priority sector micro-enterprise lending cap per borrower?",
        secondary_label="Micro-Enterprise Sub-Target Allocation",
        secondary_question="What is the mandatory micro-enterprise sub-target allocation ratio?",
        table_title="Micro-Enterprise Collateral Margin Schedule",
        tier_col="Tier",
        threshold_col="Loan Exposure",
        value_col="Collateral Margin",
        tier_rows=(("Tier 1", "Up to INR 5 lakh"), ("Tier 2", "INR 5 lakh to INR 20 lakh"), ("Tier 3", "Above INR 20 lakh")),
        tier2_question="What is the collateral margin for Tier 2 micro-enterprise loans?",
        hindi_primary_question="सूक्ष्म उद्यम ऋण के लिए अधिकतम सीमा क्या है?",
        hindi_secondary_question="सूक्ष्म उद्यम ऋण का न्यूनतम अनुपात क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/001", "2021-04-10", "initial", "INR 15 lakh", "7.5%", "5%", "10%", "15%", False),
            VersionSpec("MFCA/2023/CIR/002", "2023-05-15", "supersedes", "INR 25 lakh", "8.5%", "6%", "12%", "18%", True),
            VersionSpec("MFCA/2025/CIR/003", "2025-02-01", "supersedes", "INR 40 lakh", "10.0%", "8%", "15%", "22%", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_02_digital_wallet",
        subject="Digital Wallet Transaction and KYC Limit Norms",
        primary_label="Digital Wallet Per-Transaction Limit",
        primary_question="What is the digital wallet per-transaction limit for full-KYC accounts?",
        secondary_label="Digital Wallet Monthly Aggregate Limit",
        secondary_question="What is the digital wallet monthly aggregate limit?",
        table_title="Digital Wallet Balance Ceiling Schedule",
        tier_col="Tier",
        threshold_col="KYC Category",
        value_col="Maximum Balance",
        tier_rows=(("Tier 1", "Minimum KYC"), ("Tier 2", "Video KYC"), ("Tier 3", "Full Biometric KYC")),
        tier2_question="What is the maximum balance for Tier 2 digital wallet accounts?",
        hindi_primary_question="डिजिटल वॉलेट के लिए प्रति लेनदेन अधिकतम सीमा क्या है?",
        hindi_secondary_question="डिजिटल वॉलेट की मासिक सीमा क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/004", "2021-06-01", "initial", "INR 20,000", "INR 1,00,000", "INR 10,000", "INR 50,000", "INR 1,50,000", False),
            VersionSpec("MFCA/2022/CIR/005", "2022-09-12", "supersedes", "INR 35,000", "INR 1,50,000", "INR 15,000", "INR 75,000", "INR 2,00,000", True),
            VersionSpec("MFCA/2024/CIR/006", "2024-03-20", "supersedes", "INR 50,000", "INR 2,50,000", "INR 20,000", "INR 1,25,000", "INR 3,00,000", True),
            VersionSpec("MFCA/2025/CIR/007", "2025-06-10", "supersedes", "INR 75,000", "INR 4,00,000", "INR 25,000", "INR 2,00,000", "INR 5,00,000", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_03_liquidity_lcr",
        subject="Short-Term Liquidity Coverage Ratio Directives",
        primary_label="Minimum Liquidity Coverage Ratio (LCR)",
        primary_question="What is the minimum short-term liquidity coverage ratio (LCR)?",
        secondary_label="High-Quality Liquid Asset Buffer Floor",
        secondary_question="What is the high-quality liquid asset buffer floor?",
        table_title="Liquidity Run-Off Factor Schedule",
        tier_col="Slab",
        threshold_col="Deposit Category",
        value_col="Run-Off Factor",
        tier_rows=(("Slab A", "Insured Retail Deposits"), ("Slab B", "Uninsured Digital Deposits"), ("Slab C", "Wholesale Non-Operational")),
        tier2_question="What is the liquidity run-off factor for Slab B uninsured digital deposits?",
        hindi_primary_question="न्यूनतम तरलता अनुपात क्या है?",
        hindi_secondary_question="तरलता अनुपात का न्यूनतम बफर क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/008", "2021-07-01", "initial", "90%", "15%", "5%", "12%", "30%", False),
            VersionSpec("MFCA/2023/CIR/009", "2023-01-15", "supersedes", "100%", "18%", "6%", "15%", "35%", True),
            VersionSpec("MFCA/2025/CIR/010", "2025-01-10", "supersedes", "110%", "22%", "7.5%", "20%", "40%", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_04_filing_penalty",
        subject="Late Regulatory Filing Penalty Schedule",
        primary_label="Standard Late Regulatory Filing Grace Window",
        primary_question="What is the grace window for late regulatory filing?",
        secondary_label="Repeat Late Filing Escalation Surcharge",
        secondary_question="What is the repeat late filing escalation surcharge?",
        table_title="Late Filing Daily Penalty Schedule",
        tier_col="Slab",
        threshold_col="Overdue Duration",
        value_col="Daily Penalty",
        tier_rows=(("Slab A", "1 to 15 days overdue"), ("Slab B", "16 to 45 days overdue"), ("Slab C", "Above 45 days overdue")),
        tier2_question="What is the daily late filing penalty for Slab B overdue returns?",
        hindi_primary_question="विलंब जुर्माना के लिए छूट अवधि क्या है?",
        hindi_secondary_question="विलंब जुर्माना का अतिरिक्त प्रतिशत क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/011", "2021-08-05", "initial", "5 days", "10%", "INR 1,000", "INR 2,500", "INR 5,000", False),
            VersionSpec("MFCA/2023/CIR/012", "2023-04-01", "supersedes", "3 days", "15%", "INR 2,000", "INR 4,500", "INR 9,000", True),
            VersionSpec("MFCA/2024/CIR/013", "2024-11-18", "amends", "2 days", "20%", "INR 3,000", "INR 7,500", "INR 15,000", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_05_rural_cash",
        subject="Rural Branch Cash Retention and Vault Insurance",
        primary_label="Rural Branch Overnight Cash Retention Limit",
        primary_question="What is the rural branch overnight cash retention limit?",
        secondary_label="Rural Branch Vault Insurance Minimum Coverage",
        secondary_question="What is the rural branch vault insurance minimum coverage?",
        table_title="Rural Branch Cash Transit Ceiling Table",
        tier_col="Tier",
        threshold_col="Branch Category",
        value_col="Transit Ceiling",
        tier_rows=(("Tier 1", "Small Rural Outpost"), ("Tier 2", "Standard Rural Branch"), ("Tier 3", "Regional Rural Hub")),
        tier2_question="What is the cash transit ceiling for Tier 2 standard rural branches?",
        hindi_primary_question="ग्रामीण शाखा में नकद रखने की अधिकतम सीमा क्या है?",
        hindi_secondary_question="ग्रामीण शाखा नकद बीमा की न्यूनतम सीमा क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/014", "2021-09-10", "initial", "INR 8 lakh", "INR 12 lakh", "INR 4 lakh", "INR 10 lakh", "INR 25 lakh", False),
            VersionSpec("MFCA/2022/CIR/015", "2022-11-20", "supersedes", "INR 12 lakh", "INR 18 lakh", "INR 6 lakh", "INR 15 lakh", "INR 35 lakh", True),
            VersionSpec("MFCA/2024/CIR/016", "2024-05-05", "supersedes", "INR 18 lakh", "INR 25 lakh", "INR 8 lakh", "INR 22 lakh", "INR 50 lakh", True),
            VersionSpec("MFCA/2025/CIR/017", "2025-07-01", "supersedes", "INR 24 lakh", "INR 35 lakh", "INR 10 lakh", "INR 30 lakh", "INR 65 lakh", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_06_consumer_risk",
        subject="Unsecured Consumer Credit Risk Weight Norms",
        primary_label="Baseline Unsecured Consumer Credit Risk Weight",
        primary_question="What is the baseline risk weight for unsecured consumer credit?",
        secondary_label="Personal Credit Card Receivable Risk Weight",
        secondary_question="What is the risk weight for personal credit card receivables?",
        table_title="Unsecured Consumer Credit Risk Weight Bands",
        tier_col="Band",
        threshold_col="Borrower Debt-to-Income",
        value_col="Risk Weight",
        tier_rows=(("Band 1", "Up to 35% DTI"), ("Band 2", "36% to 50% DTI"), ("Band 3", "Above 50% DTI")),
        tier2_question="What is the unsecured consumer credit risk weight for Band 2 borrowers?",
        hindi_primary_question="उपभोक्ता ऋण के लिए जोखिम भार प्रतिशत क्या है?",
        hindi_secondary_question="उपभोक्ता क्रेडिट कार्ड ऋण का जोखिम भार क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/018", "2021-10-15", "initial", "100%", "115%", "95%", "110%", "130%", False),
            VersionSpec("MFCA/2023/CIR/019", "2023-07-22", "supersedes", "120%", "135%", "115%", "130%", "155%", True),
            VersionSpec("MFCA/2025/CIR/020", "2025-03-14", "supersedes", "135%", "150%", "125%", "145%", "175%", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_07_grievance_sla",
        subject="Customer Grievance Redressal Turnaround SLA",
        primary_label="Customer Grievance Redressal Turnaround Window",
        primary_question="What is the customer grievance redressal turnaround window?",
        secondary_label="Delayed Grievance Compensation Per Day",
        secondary_question="What is the delayed grievance compensation per day?",
        table_title="Grievance Escalation SLA Table",
        tier_col="Tier",
        threshold_col="Complaint Severity",
        value_col="Resolution Window",
        tier_rows=(("Tier 1", "Unauthorized Debit"), ("Tier 2", "Failed Settlement Dispute"), ("Tier 3", "General Service Complaint")),
        tier2_question="What is the resolution window for Tier 2 failed settlement grievance disputes?",
        hindi_primary_question="शिकायत निवारण की अधिकतम अवधि क्या है?",
        hindi_secondary_question="शिकायत निवारण में विलंब पर दैनिक जुर्माना क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/021", "2021-11-01", "initial", "15 days", "INR 100", "5 days", "10 days", "20 days", False),
            VersionSpec("MFCA/2023/CIR/022", "2023-06-10", "supersedes", "10 days", "INR 150", "3 days", "7 days", "14 days", True),
            VersionSpec("MFCA/2024/CIR/023", "2024-12-01", "supersedes", "7 days", "INR 250", "2 days", "5 days", "10 days", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_08_merchant_qr",
        subject="Merchant QR Settlement Window and Interchange Cap",
        primary_label="Merchant QR Settlement Window",
        primary_question="What is the mandatory merchant QR settlement window?",
        secondary_label="Merchant QR Interchange Fee Cap",
        secondary_question="What is the merchant QR interchange fee cap?",
        table_title="Merchant QR Interchange Slab Schedule",
        tier_col="Slab",
        threshold_col="Transaction Ticket Size",
        value_col="Interchange Fee",
        tier_rows=(("Slab A", "Up to INR 2,000"), ("Slab B", "INR 2,001 to INR 10,000"), ("Slab C", "Above INR 10,000")),
        tier2_question="What is the merchant QR interchange fee for Slab B transactions?",
        hindi_primary_question="व्यापारी QR निपटान की अवधि क्या है?",
        hindi_secondary_question="व्यापारी QR शुल्क की अधिकतम सीमा क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/024", "2021-12-05", "initial", "T+3 days", "0.90%", "0.20%", "0.55%", "0.90%", False),
            VersionSpec("MFCA/2022/CIR/025", "2022-10-18", "supersedes", "T+2 days", "0.70%", "0.10%", "0.45%", "0.70%", True),
            VersionSpec("MFCA/2024/CIR/026", "2024-02-14", "supersedes", "T+1 days", "0.50%", "0.00%", "0.35%", "0.50%", True),
            VersionSpec("MFCA/2025/CIR/027", "2025-05-20", "supersedes", "T+0 days", "0.35%", "0.00%", "0.25%", "0.35%", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_09_green_bond",
        subject="Green Bond Minimum Allocation and Disclosure Rules",
        primary_label="Green Bond Minimum Verified Project Allocation",
        primary_question="What is the green bond minimum verified project allocation ratio?",
        secondary_label="Green Bond Impact Audit Frequency",
        secondary_question="What is the required green bond impact audit frequency?",
        table_title="Green Bond Sectoral Minimum Allocation Table",
        tier_col="Band",
        threshold_col="Issuer Size",
        value_col="Minimum Green Share",
        tier_rows=(("Band 1", "Mid-Market Issuers"), ("Band 2", "Large Corporate Issuers"), ("Band 3", "Sovereign-Backed Agencies")),
        tier2_question="What is the minimum green share for Band 2 large corporate green bond issuers?",
        hindi_primary_question="ग्रीन बॉन्ड के लिए न्यूनतम आवंटन अनुपात क्या है?",
        hindi_secondary_question="ग्रीन बॉन्ड ऑडिट की अवधि क्या है?",
        versions=(
            VersionSpec("MFCA/2022/CIR/028", "2022-01-12", "initial", "70%", "12 months", "65%", "72%", "80%", False),
            VersionSpec("MFCA/2023/CIR/029", "2023-08-30", "supersedes", "80%", "9 months", "75%", "82%", "88%", True),
            VersionSpec("MFCA/2025/CIR/030", "2025-04-05", "amends", "88%", "6 months", "82%", "90%", "95%", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_10_remittance",
        subject="Cross-Border Personal Remittance Annual Ceiling",
        primary_label="Cross-Border Personal Remittance Annual Ceiling",
        primary_question="What is the cross-border personal remittance annual ceiling per remitter?",
        secondary_label="Cross-Border Remittance Per-Transfer Cap",
        secondary_question="What is the cross-border remittance per-transfer cap?",
        table_title="Cross-Border Remittance Reporting Thresholds",
        tier_col="Tier",
        threshold_col="Purpose Code Group",
        value_col="Single-Transfer Cap",
        tier_rows=(("Tier 1", "Family Maintenance"), ("Tier 2", "Overseas Education Tuition"), ("Tier 3", "Medical Treatment Abroad")),
        tier2_question="What is the single-transfer cap for Tier 2 overseas education remittance?",
        hindi_primary_question="प्रेषण के लिए वार्षिक अधिकतम सीमा क्या है?",
        hindi_secondary_question="प्रेषण प्रति लेनदेन सीमा क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/031", "2021-05-20", "initial", "USD 120,000", "USD 20,000", "USD 15,000", "USD 40,000", "USD 60,000", False),
            VersionSpec("MFCA/2023/CIR/032", "2023-03-11", "supersedes", "USD 175,000", "USD 30,000", "USD 22,000", "USD 55,000", "USD 85,000", True),
            VersionSpec("MFCA/2025/CIR/033", "2025-01-25", "supersedes", "USD 225,000", "USD 45,000", "USD 30,000", "USD 75,000", "USD 110,000", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_11_colending",
        subject="Co-Lending Partner Minimum Retention and Audit Norms",
        primary_label="Co-Lending Originator Minimum Risk Retention Ratio",
        primary_question="What is the co-lending originator minimum risk retention ratio?",
        secondary_label="Co-Lending Escrow Reconciliation Window",
        secondary_question="What is the co-lending escrow reconciliation window?",
        table_title="Co-Lending Partner Retention Schedule",
        tier_col="Slab",
        threshold_col="Loan Asset Class",
        value_col="Minimum Retention",
        tier_rows=(("Slab A", "Secured Equipment Loans"), ("Slab B", "Working Capital Lines"), ("Slab C", "Unsecured Merchant Credit")),
        tier2_question="What is the co-lending minimum retention for Slab B working capital lines?",
        hindi_primary_question="सह-ऋण के लिए न्यूनतम अनुपात क्या है?",
        hindi_secondary_question="सह-ऋण निपटान अवधि क्या है?",
        versions=(
            VersionSpec("MFCA/2021/CIR/034", "2021-07-19", "initial", "15%", "5 days", "12%", "18%", "25%", False),
            VersionSpec("MFCA/2022/CIR/035", "2022-08-25", "supersedes", "20%", "3 days", "15%", "22%", "30%", True),
            VersionSpec("MFCA/2024/CIR/036", "2024-06-15", "supersedes", "25%", "2 days", "18%", "28%", "35%", True),
            VersionSpec("MFCA/2025/CIR/037", "2025-08-01", "supersedes", "30%", "1 days", "22%", "32%", "40%", True),
        ),
    ),
    ChainSpec(
        chain_id="chain_12_cyber_incident",
        subject="Cyber Incident Reporting Window and Board Escalation",
        primary_label="Mandatory Cyber Incident Reporting Window",
        primary_question="What is the mandatory cyber incident reporting window to MFCA?",
        secondary_label="Cyber Incident Forensic Root-Cause Filing Deadline",
        secondary_question="What is the cyber incident forensic root-cause filing deadline?",
        table_title="Cyber Incident Board Notification Schedule",
        tier_col="Tier",
        threshold_col="Incident Impact Level",
        value_col="Board Notification Window",
        tier_rows=(("Tier 1", "Minor Service Degradation"), ("Tier 2", "Core Payment Outage"), ("Tier 3", "Confirmed Data Exfiltration")),
        tier2_question="What is the board notification window for Tier 2 core payment cyber outages?",
        hindi_primary_question="साइबर घटना रिपोर्टिंग की अधिकतम अवधि क्या है?",
        hindi_secondary_question="साइबर घटना रिपोर्टिंग की अंतिम अवधि क्या है?",
        versions=(
            VersionSpec("MFCA/2022/CIR/038", "2022-02-14", "initial", "12 hours", "14 days", "48 hours", "24 hours", "6 hours", False),
            VersionSpec("MFCA/2023/CIR/039", "2023-10-01", "supersedes", "6 hours", "10 days", "24 hours", "12 hours", "4 hours", True),
            VersionSpec("MFCA/2025/CIR/040", "2025-03-01", "supersedes", "3 hours", "5 days", "12 hours", "6 hours", "2 hours", True),
        ),
    ),
)

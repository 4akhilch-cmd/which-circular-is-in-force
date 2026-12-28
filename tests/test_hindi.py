"""Tests for Hindi (Devanagari) and Hinglish query translation and live Q&A."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import time

import pytest

from inforce.answer.base import extract_as_of_date
from inforce.hindi import _load_sound_vocab, match_devanagari_word, to_english_query
from inforce.live_ask import ask_live

REPO_ROOT = Path(__file__).resolve().parent.parent


# 36 examples covering all 12 circular topics (Devanagari + Hinglish + dates + what-changed)
TOPIC_EXAMPLES: list[tuple[str, str, str, str]] = [
    # 1. chain_01_micro_lending (hard scan in cache: Patram reads "RIR 40 lakhs")
    (
        "सूक्ष्म उद्यम ऋण सीमा क्या है?",
        "hi",
        "MFCA/2025/CIR/003",
        "40 lakh",
    ),
    (
        "सूक्ष्म उद्यम उप-लक्ष्य आवंटन कितना है?",
        "hi",
        "MFCA/2025/CIR/003",
        "10.0%",
    ),
    (
        "sukshma udyam lending cap kya hai?",
        "hinglish",
        "MFCA/2025/CIR/003",
        "40 lakh",
    ),
    # 2. chain_02_digital_wallet
    (
        "डिजिटल वॉलेट प्रति लेन-देन सीमा क्या है?",
        "hi",
        "MFCA/2025/CIR/007",
        "INR 75,000",
    ),
    (
        "डिजिटल वॉलेट मासिक कुल सीमा कितनी है?",
        "hi",
        "MFCA/2025/CIR/007",
        "INR 4,00,000",
    ),
    (
        "digital wallet per-transaction limit kya hai?",
        "hinglish",
        "MFCA/2025/CIR/007",
        "INR 75,000",
    ),
    # 3. chain_03_liquidity_lcr
    (
        "न्यूनतम तरलता कवरेज अनुपात क्या है?",
        "hi",
        "MFCA/2025/CIR/010",
        "110%",
    ),
    (
        "उच्च गुणवत्ता तरल संपत्ति बफर कितना है?",
        "hi",
        "MFCA/2025/CIR/010",
        "22%",
    ),
    (
        "nyuntam taralta coverage anupat kitna hai?",
        "hinglish",
        "MFCA/2025/CIR/010",
        "110%",
    ),
    # 4. chain_04_filing_penalty (its first circular's own number is misread, so the link uses the quoted date)
    (
        "देर से नियामक दाखिला छूट अवधि कितने दिन है?",
        "hi",
        "MFCA/2024/CIR/013",
        "2 days",
    ),
    (
        "बार-बार देर से फाइलिंग अधिभार कितना है?",
        "hi",
        "MFCA/2024/CIR/013",
        "20%",
    ),
    (
        "der se filing grace window kitne din hai?",
        "hinglish",
        "MFCA/2024/CIR/013",
        "2 days",
    ),
    # 5. chain_05_rural_cash
    (
        "ग्रामीण शाखा रात भर नकद रखने की सीमा क्या है?",
        "hi",
        "MFCA/2025/CIR/017",
        "INR 24 lakh",
    ),
    (
        "ग्रामीण शाखा तिजोरी बीमा न्यूनतम कवरेज कितना है?",
        "hi",
        "MFCA/2025/CIR/017",
        "INR 35 lakh",
    ),
    (
        "gramin shakha raat bhar nagad retention limit kya hai?",
        "hinglish",
        "MFCA/2025/CIR/017",
        "INR 24 lakh",
    ),
    # 6. chain_06_consumer_risk
    (
        "असुरक्षित उपभोक्ता ऋण जोखिम भार कितना है?",
        "hi",
        "MFCA/2025/CIR/020",
        "135%",
    ),
    (
        "व्यक्तिगत क्रेडिट कार्ड जोखिम भार क्या है?",
        "hi",
        "MFCA/2025/CIR/020",
        "150%",
    ),
    (
        "asurakshit upbhokta rin jokhim bhar kitna hai?",
        "hinglish",
        "MFCA/2025/CIR/020",
        "135%",
    ),
    # 7. chain_07_grievance_sla
    (
        "ग्राहक शिकायत निवारण समय सीमा कितने दिन है?",
        "hi",
        "MFCA/2024/CIR/023",
        "7 days",
    ),
    (
        "देरी से शिकायत मुआवजा प्रति दिन कितना है?",
        "hi",
        "MFCA/2024/CIR/023",
        "INR 250",
    ),
    (
        "grahak shikayat nivaran turnaround window kitne din hai?",
        "hinglish",
        "MFCA/2024/CIR/023",
        "7 days",
    ),
    # 8. chain_08_merchant_qr
    (
        "व्यापारी क्यूआर निपटान अवधि क्या है?",
        "hi",
        "MFCA/2025/CIR/027",
        "T+0 days",
    ),
    (
        "व्यापारी क्यूआर इंटरचेंज शुल्क सीमा क्या है?",
        "hi",
        "MFCA/2025/CIR/027",
        "0.35%",
    ),
    (
        "vyapari QR interchange fee cap kitna hai?",
        "hinglish",
        "MFCA/2025/CIR/027",
        "0.35%",
    ),
    # 9. chain_09_green_bond
    (
        "हरित बांड न्यूनतम आवंटन कितना है?",
        "hi",
        "MFCA/2025/CIR/030",
        "88%",
    ),
    (
        "हरित बॉन्ड ऑडिट आवृत्ति कितने महीने है?",
        "hi",
        "MFCA/2025/CIR/030",
        "6 months",
    ),
    (
        "harit bond minimum verified project allocation kitna hai?",
        "hinglish",
        "MFCA/2025/CIR/030",
        "88%",
    ),
    # 10. chain_10_remittance
    (
        "सीमा पार व्यक्तिगत प्रेषण वार्षिक सीमा क्या है?",
        "hi",
        "MFCA/2025/CIR/033",
        "USD 225,000",
    ),
    (
        "विदेश पैसे भेजने की वार्षिक सीमा कितनी है?",
        "hi",
        "MFCA/2025/CIR/033",
        "USD 225,000",
    ),
    (
        "videsh paise bhejne ki salana seema kya hai?",
        "hinglish",
        "MFCA/2025/CIR/033",
        "USD 225,000",
    ),
    # 11. chain_11_colending
    (
        "सह-उधार न्यूनतम जोखिम धारण अनुपात कितना है?",
        "hi",
        "MFCA/2025/CIR/037",
        "30%",
    ),
    (
        "सह-उधार एस्क्रो मिलान अवधि कितने दिन है?",
        "hi",
        "MFCA/2025/CIR/037",
        "1 days",
    ),
    (
        "sah-udhar originator minimum risk retention ratio kitna hai?",
        "hinglish",
        "MFCA/2025/CIR/037",
        "30%",
    ),
    # 12. chain_12_cyber_incident
    (
        "साइबर घटना रिपोर्टिंग समय सीमा कितने घंटे है?",
        "hi",
        "MFCA/2025/CIR/040",
        "3 hours",
    ),
    (
        "साइबर घटना फॉरेंसिक अंतिम तिथि कितने दिन है?",
        "hi",
        "MFCA/2025/CIR/040",
        "5 days",
    ),
    (
        "cyber ghatna reporting window kitne ghante hai?",
        "hinglish",
        "MFCA/2025/CIR/040",
        "3 hours",
    ),
]


@pytest.mark.parametrize(
    ("question", "expected_lang", "expected_doc", "expected_answer"),
    TOPIC_EXAMPLES,
)
def test_all_12_topics_hindi_and_hinglish(
    question: str,
    expected_lang: str,
    expected_doc: str,
    expected_answer: str,
) -> None:
    english_q, lang = to_english_query(question)
    assert lang == expected_lang
    assert english_q

    res = ask_live(question)
    assert res["language"] == expected_lang
    assert res["understood_as"] == english_q
    assert res["question"] == question
    assert res["inforce"]["not_found"] is False
    assert res["inforce"]["document"] == expected_doc
    assert expected_answer in res["inforce"]["answer"]


@pytest.mark.parametrize(
    ("question", "expected_lang", "expected_date"),
    [
        ("27 अप्रैल 2022 को डिजिटल वॉलेट की सीमा क्या थी?", "hi", date(2022, 4, 27)),
        ("२७ अप्रैल २०२२ को डिजिटल वॉलेट की सीमा क्या थी?", "hi", date(2022, 4, 27)),
        ("27 April 2022 tak digital wallet limit kya thi?", "hinglish", date(2022, 4, 27)),
        ("2022-04-27 को डिजिटल वॉलेट की सीमा क्या थी?", "hi", date(2022, 4, 27)),
        ("2022-04-27 tak digital wallet limit kya thi?", "hinglish", date(2022, 4, 27)),
    ],
)
def test_hindi_date_extraction_and_historical_lookup(
    question: str,
    expected_lang: str,
    expected_date: date,
) -> None:
    english_q, lang = to_english_query(question)
    assert lang == expected_lang
    assert english_q.startswith(f"As of {expected_date.isoformat()},")
    assert extract_as_of_date(english_q) == expected_date

    res = ask_live(question)
    assert res["as_of"] == expected_date.isoformat()
    assert res["inforce"]["not_found"] is False
    assert res["inforce"]["document"] == "MFCA/2021/CIR/004"
    assert res["inforce"]["answer"] == "INR 20,000"


@pytest.mark.parametrize(
    ("question", "expected_lang"),
    [
        ("डिजिटल वॉलेट सीमा में क्या बदला?", "hi"),
        ("डिजिटल वॉलेट प्रति लेन-देन सीमा में क्या बदलाव हुआ?", "hi"),
        ("digital wallet limit mein kya badla?", "hinglish"),
    ],
)
def test_what_changed_in_hindi_and_hinglish(question: str, expected_lang: str) -> None:
    english_q, lang = to_english_query(question)
    assert lang == expected_lang
    assert english_q.startswith("What changed for ")

    res = ask_live(question)
    assert res["inforce"]["not_found"] is False
    assert "replaced INR 50,000" in res["inforce"]["answer"]
    assert res["inforce"]["answer"] == "INR 75,000 (replaced INR 50,000)"


@pytest.mark.parametrize(
    "question",
    [
        "What is the digital wallet per-transaction limit for full-KYC accounts?",
        "As of 2022-04-27, what is the digital wallet per-transaction limit?",
        "What changed in the wallet limit?",
        "What is the minimum liquidity coverage ratio (LCR)?",
        "What is the rural branch overnight cash retention limit in lakh?",
        "What is the late regulatory filing grace window?",
        "What is the green bond minimum verified project allocation?",
        "What is the cyber incident reporting window for Tier 2 outage?",
        "Tell me the cross-border personal remittance annual ceiling.",
        "What is the co-lending originator minimum risk retention ratio?",
    ],
)
def test_english_questions_unchanged(question: str) -> None:
    english_q, lang = to_english_query(question)
    assert lang == "en"
    assert english_q == question

    res = ask_live(question)
    assert res["language"] == "en"
    # An English question is never translated; it may only be reworded with a rule name from the page.
    assert res["reworded"] or res["understood_as"] == question.strip()


def test_hindi_not_found_out_of_domain() -> None:
    q = "मंगल ग्रह अंतरिक्ष यान पार्किंग किराया कितना है?"
    res = ask_live(q)
    assert res["language"] == "hi"
    assert res["inforce"]["not_found"] is True


def test_demo_html_hindi_ui_elements() -> None:
    html = (REPO_ROOT / "demo" / "index.html").read_text(encoding="utf-8")
    assert "Ask in your own words or in Hindi" in html
    assert "Understood as: " in html
    assert 'lang = "hi"' in html or 'lang="hi"' in html
    assert "डिजिटल वॉलेट प्रति लेन-देन सीमा क्या है?" in html
    assert "27 अप्रैल 2022 को डिजिटल वॉलेट की सीमा क्या थी?" in html
    assert "इस प्रश्न के लिए कोई मिलान परिपत्र नहीं मिला।" in html
    assert "\u2014" not in html
    assert "innerHTML" not in html


# 56 Devanagari transliteration words covering v/w, s/sh/z/j, ph/f, t/d,
# long/short vowels, silent final e, tion/sion, double letters, nukta,
# chandrabindu, plural endings, and joined words.
SOUND_MATCH_WORDS: list[tuple[str, str]] = [
    # Prompt examples
    ("प्रोसेसिंग", "processing"),
    ("एग्रीगेट", "aggregate"),
    ("कस्टमर", "customer"),
    # v / w
    ("वॉलेट", "wallet"),
    ("वॉल्ट", "vault"),
    ("विंडो", "window"),
    ("वेरिफाइड", "verified"),
    ("वेट", "weight"),
    ("रिव्यू", "review"),
    ("एस्क्रो", "escrow"),
    # s / sh / z / j and nukta
    ("डिपॉजिट", "deposit"),
    ("डिपॉज़िट", "deposit"),
    ("इंश्योरेंस", "insurance"),
    ("इंस्योरेंस", "insurance"),
    ("एक्सपोजर", "exposure"),
    ("डिस्क्लोजर", "disclosure"),
    ("अनऑथराइज्ड", "unauthorized"),
    ("अनऑथराइज़्ड", "unauthorized"),
    ("ओवरसीज", "overseas"),
    ("ओवरसीज़", "overseas"),
    ("मार्जिन", "margin"),
    ("आउटेज", "outage"),
    # ph / f and nukta
    ("फॉरेंसिक", "forensic"),
    ("फ़ॉरेंसिक", "forensic"),
    ("फाइलिंग", "filing"),
    ("फ़ाइलिंग", "filing"),
    ("फ्रीक्वेंसी", "frequency"),
    ("बफर", "buffer"),
    # t / d dental and retroflex
    ("क्रेडिट", "credit"),
    ("डेबिट", "debit"),
    ("थ्रेशोल्ड", "threshold"),
    ("मैंडेटरी", "mandatory"),
    ("रेगुलेटरी", "regulatory"),
    ("ऑडिट", "audit"),
    # long & short vowels
    ("सीलिंग", "ceiling"),
    ("लिक्विडिटी", "liquidity"),
    ("ग्रीवांस", "grievance"),
    ("रिड्रेसल", "redressal"),
    ("रिसीवेबल", "receivable"),
    # silent final e
    ("बैलेंस", "balance"),
    ("ग्रेस", "grace"),
    ("रेमिटेंस", "remittance"),
    ("इंटरचेंज", "interchange"),
    ("सरचार्ज", "surcharge"),
    ("कम्प्लायंस", "compliance"),
    ("मेंटेनेंस", "maintenance"),
    # tion / sion as शन
    ("ट्रांजैक्शन", "transaction"),
    ("रिकॉन्सिलिएशन", "reconciliation"),
    ("कंपनसेशन", "compensation"),
    ("अलोकेशन", "allocation"),
    ("रिटेंशन", "retention"),
    ("नोटिफिकेशन", "notification"),
    ("एक्सफिल्ट्रेशन", "exfiltration"),
    ("ट्यूशन", "tuition"),
    ("एजुकेशन", "education"),
    ("सुपरसेशन", "supersession"),
    # double letters
    ("कोलैटरल", "collateral"),
    ("सेटलमेंट", "settlement"),
    ("अकाउंट", "account"),
    ("एन्युअल", "annual"),
    ("पेनल्टी", "penalty"),
    # chandrabindu
    ("अकाउँट", "account"),
    ("ब्राँच", "branch"),
    ("बँक", "bank"),
    ("अमाउँट", "amount"),
    # plural endings (English -s/-es and Hindi oblique -ों/-ियों)
    ("कस्टमर्स", "customers"),
    ("ब्रांचेज", "branches"),
    ("डिपॉजिट्स", "deposits"),
    ("ट्रांजैक्शन्स", "transactions"),
    ("लिमिट्स", "limits"),
    ("बैंड्स", "bands"),
    ("स्लैब्स", "slabs"),
    ("टियर्स", "tiers"),
    ("बैंकों", "bank"),
    ("कस्टमरों", "customer"),
    ("लिमिटों", "limit"),
    ("ब्रांचों", "branch"),
    ("पॉलिसियों", "policy"),
    # joined words
    ("माइक्रोएंटरप्राइज", "micro-enterprise"),
    ("क्रॉसबॉर्डर", "cross-border"),
    ("कोलेंडिंग", "co-lending"),
    ("डिजिटलवॉलेट", "digital wallet"),
    ("क्रेडिटकार्ड", "credit card"),
    ("प्रोसेसिंगफीस", "processing fee"),
    ("रिस्कवेट", "risk weight"),
]


@pytest.mark.parametrize(("dev_word", "expected_english"), SOUND_MATCH_WORDS)
def test_devanagari_sound_match_words(dev_word: str, expected_english: str) -> None:
    assert match_devanagari_word(dev_word) == expected_english


# 14 full Devanagari questions written in Indian office Hindi (transliterated
# English terms, split/joined words, nukta, fillers) tested end-to-end.
SOUND_MATCH_QUESTIONS: list[tuple[str, str, str]] = [
    (
        "कस्टमर ग्रीवांस रिड्रेसल टर्नअराउंड विंडो कितने दिन है?",
        "MFCA/2024/CIR/023",
        "7 days",
    ),
    (
        "मर्चेंट क्यूआर इंटरचेंज फीस कैप कितना है?",
        "MFCA/2025/CIR/027",
        "0.35%",
    ),
    (
        "रूरल ब्रांच ओवर नाइट कैश रिटेंशन लिमिट क्या है?",
        "MFCA/2025/CIR/017",
        "INR 24 lakh",
    ),
    (
        "रूरल ब्रांच वॉल्ट इंश्योरेंस मिनिमम कवरेज कितना है?",
        "MFCA/2025/CIR/017",
        "INR 35 lakh",
    ),
    (
        "ग्रीन बॉन्ड मिनिमम वेरिफाइड प्रोजेक्ट अलोकेशन कितना है?",
        "MFCA/2025/CIR/030",
        "88%",
    ),
    (
        "ग्रीन बॉन्ड इम्पैक्ट ऑडिट फ्रीक्वेंसी कितने महीने है?",
        "MFCA/2025/CIR/030",
        "6 months",
    ),
    (
        "क्रॉस बॉर्डर पर्सनल रेमिटेंस एन्युअल सीलिंग क्या है?",
        "MFCA/2025/CIR/033",
        "USD 225,000",
    ),
    (
        "को लेंडिंग ओरिजिनेटर मिनिमम रिस्क रिटेंशन रेशियो कितना है?",
        "MFCA/2025/CIR/037",
        "30%",
    ),
    (
        "को लेंडिंग एस्क्रो रिकॉन्सिलिएशन विंडो कितने दिन है?",
        "MFCA/2025/CIR/037",
        "1 days",
    ),
    (
        "साइबर इंसिडेंट मैंडेटरी रिपोर्टिंग विंडो कितने घंटे है?",
        "MFCA/2025/CIR/040",
        "3 hours",
    ),
    (
        "साइबर इंसिडेंट फ़ॉरेंसिक रूट कॉज फाइलिंग डेडलाइन कितने दिन है?",
        "MFCA/2025/CIR/040",
        "5 days",
    ),
    (
        "डिजिटलवॉलेट मंथली एग्रीगेट लिमिट कितनी है?",
        "MFCA/2025/CIR/007",
        "INR 4,00,000",
    ),
    (
        "अन सिक्योर्ड कंज्यूमर क्रेडिट रिस्क वेट कितना है?",
        "MFCA/2025/CIR/020",
        "135%",
    ),
    (
        "लेट रेगुलेटरी फाइलिंग ग्रेस विंडो कितने दिन है?",
        "MFCA/2024/CIR/013",
        "2 days",
    ),
]


@pytest.mark.parametrize(
    ("question", "expected_doc", "expected_answer"),
    SOUND_MATCH_QUESTIONS,
)
def test_devanagari_sound_match_full_questions(
    question: str,
    expected_doc: str,
    expected_answer: str,
) -> None:
    english_q, lang = to_english_query(question)
    assert lang == "hi"
    assert english_q

    res = ask_live(question)
    assert res["language"] == "hi"
    assert res["inforce"]["not_found"] is False
    assert res["inforce"]["document"] == expected_doc
    assert expected_answer in res["inforce"]["answer"]


@pytest.mark.parametrize(
    "word",
    [
        "मंगल",
        "ग्रह",
        "अंतरिक्ष",
        "पार्किंग",
        "किराया",
        "सूरज",
        "क्रिकेट",
        "मौसम",
        "तापमान",
        "ट्रेन",
        "भारत",
        "राजधानी",
        "स्कूल",
        "पानी",
    ],
)
def test_sound_match_rejects_unrelated_hindi_words(word: str) -> None:
    assert match_devanagari_word(word) is None


@pytest.mark.parametrize(
    "question",
    [
        "मंगल ग्रह अंतरिक्ष यान पार्किंग किराया कितना है?",
        "क्रिकेट विश्व कप विजेता कौन है?",
        "मौसम का तापमान कितना है?",
        "दिल्ली से मुंबई ट्रेन टिकट किराया कितना है?",
    ],
)
def test_sound_match_keeps_out_of_domain_not_found(question: str) -> None:
    res = ask_live(question)
    assert res["language"] == "hi"
    assert res["inforce"]["not_found"] is True


def test_sound_vocab_builds_once_and_loads_fast() -> None:
    _load_sound_vocab.cache_clear()
    t0 = time.perf_counter()
    v1 = _load_sound_vocab()
    elapsed = time.perf_counter() - t0
    v2 = _load_sound_vocab()

    assert len(v1) >= 200
    assert v1 is v2
    assert elapsed < 0.3

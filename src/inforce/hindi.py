"""Plain-code Hindi (Devanagari) and Hinglish query translator for English circulars."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date
from functools import lru_cache
from pathlib import Path

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUKTA = "\u093c"


def _strip_nukta(text: str) -> str:
    """Normalize Devanagari nukta variants so spelling pairs match consistently."""
    decomposed = unicodedata.normalize("NFD", text)
    cleaned = decomposed.replace(_NUKTA, "")
    return unicodedata.normalize("NFC", cleaned)


# Strictly non-English Hinglish tokens used to detect Romanized Hindi without
# ever misclassifying English questions.
_HINGLISH_MARKERS: frozenset[str] = frozenset(
    {
        "kya", "kitna", "kitni", "kitne", "kab", "kaise", "kaun", "kaunsa", "konsa", "kahan",
        "hai", "hain", "tha", "thi", "mein", "liye", "tak", "ka", "ki", "ke", "ko", "se",
        "batao", "bataiye", "bataye", "batayein", "kripya", "kripaya",
        "badla", "badlav", "badlaav", "badal",
        "seema", "sima", "nyuntam", "adhiktam", "jurmana", "jurmaana", "dand",
        "anupat", "anupaat", "dino", "dinon", "ghante", "ghanto", "ghanton", "ghanta",
        "mahine", "mahino", "mahinon", "mahina", "maah",
        "shikayat", "shikaayat", "shikayatein", "shikayaton",
        "gramin", "grameen", "shakha", "shaakha", "gaon", "dehat",
        "nagad", "nagdi", "nakad", "nakdi", "bima", "beema", "tijori",
        "vyapari", "vyaapaari", "dukandar", "dukandaar",
        "videsh", "videshi", "preshan", "bhejna", "bhejne", "bhej",
        "karz", "karj", "karja", "rin", "udhar", "udhari",
        "shulk", "lenden", "rashi", "rakam", "niyam", "paripatra",
        "abhi", "filhal", "vartaman", "vartamaan", "purana", "purani", "naya", "nayi",
        "pehle", "pahle", "baad", "samay", "avdhi", "avadhi",
        "suraksha", "jokhim", "harjana", "muavja", "muawza", "muavza", "kshatipurti",
        "chhoot", "chhut", "riyayat", "deri", "vilamb", "bilamb",
        "aavantan", "avantan", "harit", "sahrin", "sajhedar", "saajhedar",
        "bhagidar", "bhaagidar", "hissa", "hissedari", "pratishat", "feesadi", "fisadi",
        "grahak", "upbhokta", "niptara", "niptan", "nivaran", "niwaran", "samadhan",
        "hamla", "suchna", "soochana", "ghatna", "hadsa", "dakhila", "jama",
        "salana", "saalana", "varshik", "vaarshik", "masik", "maasik",
        "rozana", "rojana", "dainik", "zyada", "jyada", "jada", "kam",
        "khudra", "thok", "taralta", "chori", "padhai", "shiksha", "ilaj", "ilaaj",
        "parivar", "chikitsa", "aprail", "janvari", "farvari", "farwari",
        "sitambar", "aktubar", "aktoobar", "navambar", "nawambar", "disambar",
        "agast", "julai", "tarikh", "tareekh", "dinank",
        "purna", "pura", "poora", "sukshma", "laghu", "udyam", "udyog",
        "jamanat", "zamanat", "girvi", "girwi", "asurakshit", "vyaktigat",
        "anivarya", "zaroori", "jaruri", "dharan", "milan", "milaan",
        "parivahan", "prati", "wala", "wali", "wale", "hona", "hota", "hoti", "hote",
        "chahiye", "chaahiye", "sakta", "sakti", "sakte", "paise", "paisa", "rupaye",
        "prathmikta", "kshetra", "shesh", "satyapit", "pariyojana", "adhibhar",
        "parivartan", "sanshodhan", "bhar", "bhaar", "upkaran", "punjee", "punji",
        "anadhikrit", "asafal", "viphala", "samanya", "seva", "nikasi",
    }
)

_HINGLISH_PHRASE_MARKERS: tuple[str, ...] = (
    "kam se kam",
    "zyada se zyada",
    "jyada se jyada",
    "jada se jada",
    "kya badla",
    "kya hai",
    "kitna hai",
    "kitni hai",
    "kitne din",
    "ke liye",
    "ke anusar",
    "ke tahat",
    "der se",
    "raat bhar",
    "har din",
    "har mahine",
    "har saal",
    "ek baar",
)

# Month names (Devanagari without nukta + Hinglish + English)
_MONTH_MAP: dict[str, int] = {
    "जनवरी": 1, "janvari": 1, "january": 1, "jan": 1,
    "फरवरी": 2, "farvari": 2, "farwari": 2, "february": 2, "feb": 2,
    "मार्च": 3, "march": 3, "mar": 3,
    "अप्रैल": 4, "अप्रेल": 4, "aprail": 4, "april": 4, "apr": 4,
    "मई": 5, "mai": 5, "may": 5,
    "जून": 6, "june": 6, "jun": 6,
    "जुलाई": 7, "जुलाइ": 7, "julai": 7, "july": 7, "jul": 7,
    "अगस्त": 8, "agast": 8, "august": 8, "aug": 8,
    "सितंबर": 9, "सितम्बर": 9, "sitambar": 9, "september": 9, "sep": 9, "sept": 9,
    "अक्टूबर": 10, "अक्तूबर": 10, "aktubar": 10, "aktoobar": 10, "october": 10, "oct": 10,
    "नवंबर": 11, "नवम्बर": 11, "navambar": 11, "nawambar": 11, "november": 11, "nov": 11,
    "दिसंबर": 12, "दिसम्बर": 12, "disambar": 12, "december": 12, "dec": 12,
}

_MONTH_ALT = "|".join(re.escape(m) for m in sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_DATE_PREFIX = r"(?:(?:दिनांक|तारीख|ता\.?|tarikh|tareekh|dinank|as\s+of|as\s+on|effective\s+on|on\s+date|on|dated?)\s+)?"
_DATE_SUFFIX = (
    r"(?:\s*(?:की\s+तारीख\s+को|की\s+स्थिति\s+में|के\s+अनुसार|के\s+दिन|को|तक|से|पर|"
    r"ki\s+tarikh\s+ko|ke\s+anusar|ko|tak|se|par))?"
)

_ISO_DATE_RE = re.compile(
    _DATE_PREFIX + r"(\d{4})-(\d{1,2})-(\d{1,2})" + _DATE_SUFFIX,
    re.IGNORECASE,
)
_DMY_MONTH_RE = re.compile(
    _DATE_PREFIX + r"(\d{1,2})(?:st|nd|rd|th)?\s+(" + _MONTH_ALT + r"),?\s+(\d{4})" + _DATE_SUFFIX,
    re.IGNORECASE,
)
_MDY_MONTH_RE = re.compile(
    _DATE_PREFIX + r"(" + _MONTH_ALT + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})" + _DATE_SUFFIX,
    re.IGNORECASE,
)
_DMY_NUM_RE = re.compile(
    _DATE_PREFIX + r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})" + _DATE_SUFFIX,
    re.IGNORECASE,
)

# Phrases indicating a "what changed" question (Devanagari without nukta + Hinglish)
_WHAT_CHANGED_PHRASES: tuple[str, ...] = (
    "क्या बदलाव हुआ है",
    "क्या बदलाव आया है",
    "क्या परिवर्तन हुआ है",
    "क्या संशोधन हुआ है",
    "क्या बदल गया है",
    "क्या बदलाव हुआ",
    "क्या बदलाव आया",
    "क्या परिवर्तन हुआ",
    "क्या संशोधन हुआ",
    "क्या बदल गया",
    "क्या बदला है",
    "क्या बदलाव है",
    "क्या परिवर्तन है",
    "बदलाव क्या हुआ",
    "बदलाव क्या है",
    "कैसे बदल गया",
    "क्या बदला",
    "क्या बदलाव",
    "क्या परिवर्तन",
    "क्या संशोधन",
    "बदलाव क्या",
    "कैसे बदला",
    "kya badlav hua hai",
    "kya badlaav hua hai",
    "kya badal gaya hai",
    "kya change hua hai",
    "kya parivartan hua hai",
    "kya badlav hua",
    "kya badlaav hua",
    "kya badal gaya",
    "kya change hua",
    "kya change aaya",
    "kya parivartan hua",
    "kya badla hai",
    "kya badlav hai",
    "kya badlaav hai",
    "badlav kya hai",
    "badlaav kya hai",
    "kya badla",
    "kya badlav",
    "kya badlaav",
    "kya parivartan",
    "kaise badla",
    "what changed",
)

_WHAT_CHANGED_RE = re.compile(
    "(?:"
    + "|".join(
        (
            r"(?<![\u0900-\u097F])" + re.escape(p) + r"(?![\u0900-\u097F])"
            if _DEVANAGARI_RE.search(p)
            else r"(?<![A-Za-z0-9])" + re.escape(p) + r"(?![A-Za-z0-9])"
        )
        for p in sorted(_WHAT_CHANGED_PHRASES, key=len, reverse=True)
    )
    + ")",
    re.IGNORECASE,
)

# Comprehensive glossary covering all 12 circular topics, common banking and
# regulatory terms, spelling variants, plurals, and Hindi/Hinglish fillers.
# Keys with Devanagari are normalized (nukta-stripped) at load time.
# Empty-string values drop grammatical glue/postpositions so BM25 and concept
# coverage match English circular vocabulary cleanly.
_RAW_GLOSSARY: dict[str, str] = {
    # --- Topic 1: Priority Sector Micro-Enterprise Lending ---
    "प्राथमिकता क्षेत्र सूक्ष्म उद्यम ऋण सीमा": "priority sector micro-enterprise lending cap",
    "प्राथमिकता क्षेत्र सूक्ष्म उद्यम": "priority sector micro-enterprise",
    "प्राथमिकता क्षेत्र": "priority sector",
    "सूक्ष्म उद्यम उप-लक्ष्य आवंटन": "micro-enterprise sub-target allocation",
    "सूक्ष्म उद्यम उप लक्ष्य आवंटन": "micro-enterprise sub-target allocation",
    "सूक्ष्म उद्यम जमानत मार्जिन": "micro-enterprise collateral margin",
    "सूक्ष्म उद्यम ऋण सीमा": "micro-enterprise lending cap",
    "सूक्ष्म उद्यम ऋण": "micro-enterprise lending",
    "सूक्ष्म उद्यम": "micro-enterprise",
    "सूक्ष्म उद्यमों": "micro-enterprise",
    "लघु उद्यम": "micro-enterprise",
    "लघु उद्यमों": "micro-enterprise",
    "छोटे व्यापार": "micro-enterprise",
    "छोटे उद्योग": "micro-enterprise",
    "छोटे व्यवसाय": "micro-enterprise",
    "उप-लक्ष्य": "sub-target",
    "उप लक्ष्य": "sub-target",
    "सब-टारगेट": "sub-target",
    "सब टारगेट": "sub-target",
    "जमानत मार्जिन": "collateral margin",
    "गिरवी मार्जिन": "collateral margin",
    "कोलैटरल मार्जिन": "collateral margin",
    "जमानत": "collateral",
    "गिरवी": "collateral",
    "कोलैटरल": "collateral",
    "मार्जिन": "margin",
    "ऋण एक्सपोजर": "loan exposure",
    "कर्ज सीमा": "lending cap",
    "ऋण सीमा": "lending cap",
    "लोन सीमा": "lending cap",
    "उधार सीमा": "lending cap",
    "prathmikta kshetra": "priority sector",
    "sukshma udyam": "micro-enterprise",
    "laghu udyam": "micro-enterprise",
    "chhote vyapar": "micro-enterprise",
    "chote vyapar": "micro-enterprise",
    "chhote udyog": "micro-enterprise",
    "chote udyog": "micro-enterprise",
    "micro udyam": "micro-enterprise",
    "up-lakshya": "sub-target",
    "up lakshya": "sub-target",
    "uplakshya": "sub-target",
    "jamanat margin": "collateral margin",
    "zamanat margin": "collateral margin",
    "girvi margin": "collateral margin",
    "jamanat": "collateral",
    "zamanat": "collateral",
    "girvi": "collateral",
    "girwi": "collateral",

    # --- Topic 2: Digital Wallet Transaction & KYC Limits ---
    "डिजिटल वॉलेट प्रति लेन-देन सीमा": "digital wallet per-transaction limit",
    "डिजिटल वॉलेट प्रति लेनदेन सीमा": "digital wallet per-transaction limit",
    "डिजिटल वॉलेट मासिक कुल सीमा": "digital wallet monthly aggregate limit",
    "डिजिटल वॉलेट मासिक सीमा": "digital wallet monthly aggregate limit",
    "डिजिटल वॉलेट अधिकतम शेष": "digital wallet maximum balance",
    "डिजिटल वॉलेट बैलेंस सीमा": "digital wallet balance ceiling",
    "डिजिटल वॉलेट शेष सीमा": "digital wallet balance ceiling",
    "डिजिटल वॉलेट की सीमा": "digital wallet per-transaction limit",
    "डिजिटल वॉलेट सीमा": "digital wallet per-transaction limit",
    "डिजिटल वॉलेट": "digital wallet",
    "डिजिटल वालेट": "digital wallet",
    "डिजिटल बटुआ": "digital wallet",
    "ई-वॉलेट": "digital wallet",
    "ई वॉलेट": "digital wallet",
    "वॉलेट": "digital wallet",
    "वालेट": "digital wallet",
    "बटुआ": "digital wallet",
    "प्रति लेन-देन": "per-transaction",
    "प्रति लेनदेन": "per-transaction",
    "हर लेन-देन": "per-transaction",
    "हर लेनदेन": "per-transaction",
    "एक लेन-देन": "per-transaction",
    "एक लेनदेन": "per-transaction",
    "एक बार में लेनदेन": "per-transaction",
    "लेन-देन": "transaction",
    "लेनदेन": "transaction",
    "ट्रांजैक्शन": "transaction",
    "ट्रांजेक्शन": "transaction",
    "मासिक कुल": "monthly aggregate",
    "मासिक समग्र": "monthly aggregate",
    "मासिक": "monthly",
    "हर महीने": "monthly",
    "प्रति माह": "monthly",
    "महीने की कुल": "monthly aggregate",
    "महीने का कुल": "monthly aggregate",
    "महीने की": "monthly",
    "महीने का": "monthly",
    "पूर्ण बायोमेट्रिक केवाईसी": "full biometric KYC",
    "पूर्ण केवाईसी": "full biometric KYC",
    "पूरा केवाईसी": "full biometric KYC",
    "फुल केवाईसी": "full biometric KYC",
    "बायोमेट्रिक केवाईसी": "full biometric KYC",
    "वीडियो केवाईसी": "video KYC",
    "न्यूनतम केवाईसी": "minimum KYC",
    "कम से कम केवाईसी": "minimum KYC",
    "मिनी केवाईसी": "minimum KYC",
    "केवाईसी": "KYC",
    "के.वाई.सी.": "KYC",
    "शेष राशि": "balance",
    "जमा राशि": "balance",
    "बैलेंस": "balance",
    "शेष": "balance",
    "digital wallet ki seema": "digital wallet per-transaction limit",
    "digital wallet ki sima": "digital wallet per-transaction limit",
    "digital wallet ki limit": "digital wallet per-transaction limit",
    "digital wallet seema": "digital wallet per-transaction limit",
    "digital wallet limit": "digital wallet per-transaction limit",
    "digital wallet": "digital wallet",
    "prati lenden": "per-transaction",
    "prati len-den": "per-transaction",
    "har lenden": "per-transaction",
    "ek lenden": "per-transaction",
    "per transaction": "per-transaction",
    "lenden": "transaction",
    "len-den": "transaction",
    "masik kul": "monthly aggregate",
    "maasik kul": "monthly aggregate",
    "masik": "monthly",
    "maasik": "monthly",
    "har mahine": "monthly",
    "purna kyc": "full biometric KYC",
    "pura kyc": "full biometric KYC",
    "poora kyc": "full biometric KYC",
    "full kyc": "full biometric KYC",
    "biometric kyc": "full biometric KYC",
    "video kyc": "video KYC",
    "nyuntam kyc": "minimum KYC",
    "minimum kyc": "minimum KYC",
    "shesh rashi": "balance",
    "shesh": "balance",

    # --- Topic 3: Short-Term Liquidity Coverage Ratio (LCR) ---
    "न्यूनतम तरलता कवरेज अनुपात": "minimum liquidity coverage ratio LCR",
    "तरलता कवरेज अनुपात": "liquidity coverage ratio LCR",
    "लिक्विडिटी कवरेज रेशियो": "liquidity coverage ratio LCR",
    "लिक्विडिटी कवरेज अनुपात": "liquidity coverage ratio LCR",
    "उच्च गुणवत्ता तरल संपत्ति बफर": "high-quality liquid asset buffer floor",
    "उच्च गुणवत्ता वाली तरल संपत्ति": "high-quality liquid asset",
    "तरल संपत्ति बफर": "liquid asset buffer floor",
    "तरल संपत्ति": "liquid asset",
    "एलसीआर": "LCR",
    "एल.सी.आर.": "LCR",
    "तरलता": "liquidity",
    "लिक्विडिटी": "liquidity",
    "कवरेज अनुपात": "coverage ratio",
    "कवरेज": "coverage",
    "बफर फ्लोर": "buffer floor",
    "बफर": "buffer",
    "रन-ऑफ फैक्टर": "run-off factor",
    "रन ऑफ फैक्टर": "run-off factor",
    "रन-ऑफ": "run-off factor",
    "निकासी दर": "run-off factor",
    "बीमित खुदरा जमा": "insured retail deposits",
    "गैर-बीमित डिजिटल जमा": "uninsured digital deposits",
    "असुरक्षित डिजिटल जमा": "uninsured digital deposits",
    "थोक जमा": "wholesale non-operational",
    "खुदरा जमा": "retail deposits",
    "रिटेल जमा": "retail deposits",
    "रिटेल डिपॉजिट": "retail deposits",
    "बीमित": "insured",
    "गैर-बीमित": "uninsured",
    "खुदरा": "retail",
    "थोक": "wholesale",
    "डिपॉजिट": "deposits",
    "जमा": "deposits",
    "taralta coverage anupat": "liquidity coverage ratio LCR",
    "taralta": "liquidity",
    "khudra jama": "retail deposits",
    "thok jama": "wholesale non-operational",
    "khudra": "retail",
    "thok": "wholesale",
    "jama": "deposits",

    # --- Topic 4: Late Regulatory Filing Penalty ---
    "देर से नियामक दाखिला": "late regulatory filing",
    "देरी से नियामक फाइलिंग": "late regulatory filing",
    "देर से फाइलिंग": "late filing",
    "देरी से फाइलिंग": "late filing",
    "देर से दाखिला": "late filing",
    "देरी से दाखिला": "late filing",
    "विलंबित दाखिला": "late filing",
    "विलंबित फाइलिंग": "late filing",
    "बार-बार देर से फाइलिंग": "repeat late filing",
    "बार-बार देरी": "repeat late",
    "दोबारा देरी": "repeat late",
    "छूट अवधि": "grace window",
    "रियायत अवधि": "grace window",
    "अतिरिक्त समय": "grace window",
    "ग्रेस पीरियड": "grace window",
    "ग्रेस विंडो": "grace window",
    "दैनिक जुर्माना": "daily penalty",
    "रोजाना जुर्माना": "daily penalty",
    "प्रति दिन जुर्माना": "daily penalty",
    "हर दिन जुर्माना": "daily penalty",
    "जुर्माना": "penalty",
    "जुर्माने": "penalty",
    "अर्थदंड": "penalty",
    "दंड": "penalty",
    "पेनल्टी": "penalty",
    "अधिभार": "escalation surcharge",
    "अतिरिक्त शुल्क": "surcharge",
    "सरचार्ज": "surcharge",
    "नियामक": "regulatory",
    "नियामकीय": "regulatory",
    "रेगुलेटरी": "regulatory",
    "दाखिला": "filing",
    "फाइलिंग": "filing",
    "दाखिल": "filing",
    "बकाया": "overdue",
    "देरी": "late",
    "देर": "late",
    "विलंब": "late",
    "बिलंब": "late",
    "der se filing": "late filing",
    "deri se filing": "late filing",
    "der se dakhila": "late filing",
    "deri se dakhila": "late filing",
    "chhoot avadhi": "grace window",
    "chhut avadhi": "grace window",
    "riyayat avadhi": "grace window",
    "grace period": "grace window",
    "rozana jurmana": "daily penalty",
    "rojana jurmana": "daily penalty",
    "dainik jurmana": "daily penalty",
    "daily jurmana": "daily penalty",
    "prati din jurmana": "daily penalty",
    "har din jurmana": "daily penalty",
    "jurmana": "penalty",
    "jurmaana": "penalty",
    "dand": "penalty",
    "adhibhar": "surcharge",
    "dakhila": "filing",
    "deri": "late",
    "vilamb": "late",
    "bilamb": "late",

    # --- Topic 5: Rural Branch Cash Retention & Vault Insurance ---
    "ग्रामीण शाखा रात भर नकद रखने की सीमा": "rural branch overnight cash retention limit",
    "ग्रामीण शाखा रात्रि नकद सीमा": "rural branch overnight cash retention limit",
    "ग्रामीण शाखा नकद सीमा": "rural branch overnight cash retention limit",
    "ग्रामीण शाखा तिजोरी बीमा": "rural branch vault insurance",
    "ग्रामीण शाखा नकद पारगमन सीमा": "rural branch cash transit ceiling",
    "ग्रामीण शाखा": "rural branch",
    "ग्रामीण शाखाओं": "rural branch",
    "गांव की शाखा": "rural branch",
    "गाँव की शाखा": "rural branch",
    "देहात शाखा": "rural branch",
    "छोटी ग्रामीण चौकी": "small rural outpost",
    "मानक ग्रामीण शाखा": "standard rural branch",
    "क्षेत्रीय ग्रामीण केंद्र": "regional rural hub",
    "ग्रामीण": "rural",
    "गाँव": "rural",
    "गांव": "rural",
    "देहात": "rural",
    "शाखा": "branch",
    "शाखाओं": "branch",
    "ब्रांच": "branch",
    "रात भर": "overnight",
    "रात्रि": "overnight",
    "ओवरनाइट": "overnight",
    "नकद रखने की सीमा": "cash retention limit",
    "नकदी रखने की सीमा": "cash retention limit",
    "नगद रखने की सीमा": "cash retention limit",
    "नकद": "cash",
    "नकदी": "cash",
    "नगद": "cash",
    "नगदी": "cash",
    "कैश": "cash",
    "तिजोरी बीमा": "vault insurance",
    "वॉल्ट बीमा": "vault insurance",
    "तिजोरी": "vault",
    "वॉल्ट": "vault",
    "वाल्ट": "vault",
    "बीमा": "insurance",
    "इंश्योरेंस": "insurance",
    "पारगमन": "transit",
    "परिवहन": "transit",
    "ट्रांजिट": "transit",
    "gramin shakha": "rural branch",
    "grameen shakha": "rural branch",
    "gaon ki shakha": "rural branch",
    "rural shakha": "rural branch",
    "gramin": "rural",
    "grameen": "rural",
    "gaon": "rural",
    "dehat": "rural",
    "shakha": "branch",
    "shaakha": "branch",
    "raat bhar": "overnight",
    "nakad": "cash",
    "nakdi": "cash",
    "nagad": "cash",
    "nagdi": "cash",
    "tijori bima": "vault insurance",
    "tijori": "vault",
    "bima": "insurance",
    "beema": "insurance",
    "parivahan": "transit",

    # --- Topic 6: Unsecured Consumer Credit Risk Weight ---
    "असुरक्षित उपभोक्ता ऋण जोखिम भार": "unsecured consumer credit risk weight",
    "असुरक्षित उपभोक्ता कर्ज जोखिम भार": "unsecured consumer credit risk weight",
    "व्यक्तिगत क्रेडिट कार्ड जोखिम भार": "personal credit card receivable risk weight",
    "क्रेडिट कार्ड प्राप्य जोखिम भार": "credit card receivable risk weight",
    "क्रेडिट कार्ड जोखिम भार": "credit card receivable risk weight",
    "असुरक्षित उपभोक्ता ऋण": "unsecured consumer credit",
    "असुरक्षित उपभोक्ता कर्ज": "unsecured consumer credit",
    "बिना गारंटी उपभोक्ता ऋण": "unsecured consumer credit",
    "बिना जमानत उपभोक्ता ऋण": "unsecured consumer credit",
    "असुरक्षित": "unsecured",
    "बिना गारंटी": "unsecured",
    "बिना जमानत": "unsecured",
    "अनसिक्योर्ड": "unsecured",
    "उपभोक्ता ऋण": "consumer credit",
    "उपभोक्ता कर्ज": "consumer credit",
    "उपभोक्ता": "consumer",
    "कंज्यूमर": "consumer",
    "जोखिम भार": "risk weight",
    "रिस्क वेट": "risk weight",
    "जोखिम वजन": "risk weight",
    "क्रेडिट कार्ड": "credit card",
    "प्राप्य": "receivable",
    "व्यक्तिगत": "personal",
    "पर्सनल": "personal",
    "निजी": "personal",
    "डीटीआई": "DTI",
    "ऋण-आय अनुपात": "debt-to-income DTI",
    "कर्ज-आय अनुपात": "debt-to-income DTI",
    "बैंड": "band",
    "asurakshit upbhokta rin": "unsecured consumer credit",
    "asurakshit": "unsecured",
    "bina guarantee": "unsecured",
    "bina jamanat": "unsecured",
    "upbhokta rin": "consumer credit",
    "upbhokta karz": "consumer credit",
    "upbhokta": "consumer",
    "jokhim bhar": "risk weight",
    "jokhim bhaar": "risk weight",
    "vyaktigat": "personal",

    # --- Topic 7: Customer Grievance Redressal SLA ---
    "ग्राहक शिकायत निवारण समय सीमा": "customer grievance redressal turnaround window",
    "ग्राहक शिकायत निवारण अवधि": "customer grievance redressal turnaround window",
    "ग्राहक शिकायत निवारण": "customer grievance redressal",
    "ग्राहक शिकायत": "customer grievance",
    "शिकायत निवारण": "grievance redressal",
    "शिकायत निपटारा": "grievance redressal",
    "शिकायत समाधान": "grievance redressal",
    "देरी से शिकायत मुआवजा": "delayed grievance compensation per day",
    "शिकायत मुआवजा": "grievance compensation per day",
    "प्रति दिन मुआवजा": "compensation per day",
    "अनधिकृत डेबिट": "unauthorized debit",
    "बिना अनुमति कटौती": "unauthorized debit",
    "असफल निपटान विवाद": "failed settlement dispute",
    "असफल निपटान": "failed settlement dispute",
    "सामान्य सेवा शिकायत": "general service complaint",
    "ग्राहक": "customer",
    "ग्राहकों": "customer",
    "कस्टमर": "customer",
    "शिकायत": "grievance",
    "शिकायतें": "grievance",
    "शिकायतों": "grievance",
    "निवारण": "redressal",
    "निपटारा": "redressal",
    "समाधान": "resolution",
    "मुआवजा": "compensation",
    "क्षतिपूर्ति": "compensation",
    "हर्जाना": "compensation",
    "एसएलए": "SLA",
    "grahak shikayat nivaran": "customer grievance redressal",
    "grahak shikayat": "customer grievance",
    "shikayat nivaran": "grievance redressal",
    "shikayat niptara": "grievance redressal",
    "shikayat samadhan": "grievance redressal",
    "grahak": "customer",
    "shikayat": "grievance",
    "shikaayat": "grievance",
    "shikayatein": "grievance",
    "shikayaton": "grievance",
    "nivaran": "redressal",
    "niwaran": "redressal",
    "niptara": "redressal",
    "samadhan": "resolution",
    "muavja": "compensation",
    "muawza": "compensation",
    "muavza": "compensation",
    "kshatipurti": "compensation",
    "harjana": "compensation",
    "anadhikrit debit": "unauthorized debit",

    # --- Topic 8: Merchant QR Settlement & Interchange ---
    "व्यापारी क्यूआर निपटान अवधि": "merchant QR settlement window",
    "व्यापारी क्यूआर निपटान": "merchant QR settlement",
    "व्यापारी क्यूआर इंटरचेंज शुल्क": "merchant QR interchange fee cap",
    "व्यापारी क्यूआर": "merchant QR",
    "दुकानदार क्यूआर": "merchant QR",
    "मर्चेंट क्यूआर": "merchant QR",
    "क्यूआर कोड": "QR",
    "क्यूआर": "QR",
    "क्यू.आर.": "QR",
    "व्यापारी": "merchant",
    "व्यापारियों": "merchant",
    "दुकानदार": "merchant",
    "दुकानदारों": "merchant",
    "मर्चेंट": "merchant",
    "इंटरचेंज शुल्क": "interchange fee",
    "इंटरचेंज फीस": "interchange fee",
    "इंटरचेंज": "interchange",
    "निपटान अवधि": "settlement window",
    "सेटलमेंट अवधि": "settlement window",
    "निपटान": "settlement",
    "सेटलमेंट": "settlement",
    "शुल्क": "fee",
    "फीस": "fee",
    "vyapari qr": "merchant QR",
    "dukandar qr": "merchant QR",
    "vyapari": "merchant",
    "vyaapaari": "merchant",
    "dukandar": "merchant",
    "dukandaar": "merchant",
    "niptan": "settlement",
    "shulk": "fee",

    # --- Topic 9: Green Bond Minimum Allocation & Disclosure ---
    "हरित बांड न्यूनतम आवंटन": "green bond minimum verified project allocation",
    "हरित बॉन्ड न्यूनतम आवंटन": "green bond minimum verified project allocation",
    "ग्रीन बांड न्यूनतम आवंटन": "green bond minimum verified project allocation",
    "ग्रीन बॉन्ड न्यूनतम आवंटन": "green bond minimum verified project allocation",
    "हरित बांड ऑडिट आवृत्ति": "green bond impact audit frequency",
    "हरित बॉन्ड ऑडिट आवृत्ति": "green bond impact audit frequency",
    "हरित बांड": "green bond",
    "हरित बॉन्ड": "green bond",
    "ग्रीन बांड": "green bond",
    "ग्रीन बॉन्ड": "green bond",
    "हरित": "green",
    "ग्रीन": "green",
    "बांड": "bond",
    "बॉन्ड": "bond",
    "बंधपत्र": "bond",
    "सत्यापित परियोजना": "verified project",
    "परियोजना": "project",
    "प्रोजेक्ट": "project",
    "सत्यापित": "verified",
    "प्रभाव ऑडिट": "impact audit",
    "लेखा परीक्षा": "audit",
    "अंकेक्षण": "audit",
    "ऑडिट": "audit",
    "आवृत्ति": "frequency",
    "कितनी बार": "frequency",
    "प्रकटीकरण": "disclosure",
    "बड़े कॉर्पोरेट जारीकर्ता": "large corporate issuers",
    "जारीकर्ता": "issuers",
    "harit bond": "green bond",
    "harit": "green",
    "satyapit": "verified",
    "pariyojana": "project",

    # --- Topic 10: Cross-Border Personal Remittance ---
    "सीमा पार व्यक्तिगत प्रेषण वार्षिक सीमा": "cross-border personal remittance annual ceiling",
    "सीमा पार प्रेषण वार्षिक सीमा": "cross-border personal remittance annual ceiling",
    "सीमा पार प्रेषण": "cross-border remittance",
    "विदेश पैसे भेजने की वार्षिक सीमा": "cross-border personal remittance annual ceiling",
    "विदेश पैसा भेजने की वार्षिक सीमा": "cross-border personal remittance annual ceiling",
    "विदेश पैसे भेजने की सीमा": "cross-border personal remittance annual ceiling",
    "विदेश पैसा भेजने की सीमा": "cross-border personal remittance annual ceiling",
    "विदेश में पैसे भेजने": "cross-border remittance",
    "विदेश पैसे भेजने": "cross-border remittance",
    "विदेश पैसा भेजने": "cross-border remittance",
    "विदेश पैसे भेजना": "cross-border remittance",
    "विदेश पैसा भेजना": "cross-border remittance",
    "विदेशी प्रेषण": "cross-border remittance",
    "अंतरराष्ट्रीय प्रेषण": "cross-border remittance",
    "अंतर्राष्ट्रीय प्रेषण": "cross-border remittance",
    "सीमा पार": "cross-border",
    "अंतरराष्ट्रीय": "cross-border",
    "अंतर्राष्ट्रीय": "cross-border",
    "विदेश शिक्षा": "overseas education tuition",
    "विदेशी शिक्षा": "overseas education tuition",
    "विदेश में पढ़ाई": "overseas education tuition",
    "विदेश में इलाज": "medical treatment abroad",
    "परिवार भरण-पोषण": "family maintenance",
    "परिवार खर्च": "family maintenance",
    "प्रेषण": "remittance",
    "रेमिटेंस": "remittance",
    "विदेशी": "cross-border",
    "विदेश": "cross-border",
    "प्रति ट्रांसफर": "per-transfer",
    "एक ट्रांसफर": "single-transfer",
    "वार्षिक": "annual",
    "सालाना": "annual",
    "हर साल": "annual",
    "प्रति वर्ष": "annual",
    "साल की": "annual",
    "साल का": "annual",
    "चिकित्सा": "medical treatment abroad",
    "इलाज": "medical treatment abroad",
    "शिक्षा": "overseas education tuition",
    "पढाई": "overseas education tuition",
    "परिवार": "family maintenance",
    "videsh paise bhejne": "cross-border remittance",
    "videsh paisa bhejne": "cross-border remittance",
    "videsh paise bhejna": "cross-border remittance",
    "videsh paisa bhejna": "cross-border remittance",
    "seema paar": "cross-border",
    "videshi preshan": "cross-border remittance",
    "videshi": "cross-border",
    "videsh": "cross-border",
    "preshan": "remittance",
    "salana": "annual",
    "saalana": "annual",
    "varshik": "annual",
    "vaarshik": "annual",
    "har saal": "annual",
    "prati transfer": "per-transfer",
    "shiksha": "overseas education tuition",
    "padhai": "overseas education tuition",
    "chikitsa": "medical treatment abroad",
    "ilaj": "medical treatment abroad",
    "ilaaj": "medical treatment abroad",
    "parivar": "family maintenance",

    # --- Topic 11: Co-Lending Partner Minimum Retention ---
    "सह-उधार भागीदार न्यूनतम धारण": "co-lending partner minimum retention",
    "सह-उधार न्यूनतम जोखिम धारण अनुपात": "co-lending originator minimum risk retention ratio",
    "सह-ऋण न्यूनतम जोखिम धारण अनुपात": "co-lending originator minimum risk retention ratio",
    "सह-उधार एस्क्रो मिलान": "co-lending escrow reconciliation window",
    "सह-उधार": "co-lending",
    "सह उधार": "co-lending",
    "सह-ऋण": "co-lending",
    "सह ऋण": "co-lending",
    "को-लेंडिंग": "co-lending",
    "को लेंडिंग": "co-lending",
    "जोखिम धारण अनुपात": "risk retention ratio",
    "जोखिम धारण": "risk retention",
    "रिस्क रिटेंशन": "risk retention",
    "एस्क्रो मिलान": "escrow reconciliation",
    "एस्क्रो": "escrow",
    "मिलान": "reconciliation",
    "भागीदार": "partner",
    "साझेदार": "partner",
    "पार्टनर": "partner",
    "धारण": "retention",
    "रिटेंशन": "retention",
    "कार्यशील पूंजी": "working capital",
    "उपकरण ऋण": "secured equipment loans",
    "sah-udhar": "co-lending",
    "sah udhar": "co-lending",
    "sah-rin": "co-lending",
    "sah rin": "co-lending",
    "sahrin": "co-lending",
    "colending": "co-lending",
    "co lending": "co-lending",
    "jokhim dharan": "risk retention",
    "bhagidar": "partner",
    "bhaagidar": "partner",
    "sajhedar": "partner",
    "saajhedar": "partner",
    "dharan": "retention",
    "milan": "reconciliation",
    "milaan": "reconciliation",

    # --- Topic 12: Cyber Incident Reporting & Board Escalation ---
    "साइबर घटना रिपोर्टिंग समय सीमा": "mandatory cyber incident reporting window",
    "साइबर घटना रिपोर्टिंग अवधि": "mandatory cyber incident reporting window",
    "साइबर घटना रिपोर्टिंग": "cyber incident reporting",
    "साइबर घटना बोर्ड सूचना": "cyber incident board notification window",
    "साइबर घटना फॉरेंसिक": "cyber incident forensic root-cause filing deadline",
    "साइबर घटना": "cyber incident",
    "साइबर हादसा": "cyber incident",
    "साइबर हमला": "cyber incident",
    "साइबर अपराध": "cyber incident",
    "साइबर": "cyber",
    "घटना": "incident",
    "हादसा": "incident",
    "हमला": "incident",
    "बोर्ड सूचना": "board notification",
    "बोर्ड को सूचना": "board notification",
    "बोर्ड अधिसूचना": "board notification",
    "निदेशक मंडल": "board",
    "बोर्ड": "board",
    "फॉरेंसिक": "forensic",
    "फोरेंसिक": "forensic",
    "मूल कारण": "root-cause",
    "रूट कॉज": "root-cause",
    "डेटा चोरी": "confirmed data exfiltration",
    "डाटा चोरी": "confirmed data exfiltration",
    "डेटा लीक": "confirmed data exfiltration",
    "डाटा लीक": "confirmed data exfiltration",
    "पेमेंट आउटेज": "core payment outage",
    "भुगतान ठप": "core payment outage",
    "रिपोर्टिंग": "reporting",
    "रिपोर्ट करने": "reporting",
    "रिपोर्ट करना": "reporting",
    "सूचना देने": "reporting",
    "सूचना देना": "reporting",
    "सूचना": "notification",
    "अनिवार्य": "mandatory",
    "जरूरी": "mandatory",
    "अंतिम तिथि": "deadline",
    "डेडलाइन": "deadline",
    "cyber ghatna": "cyber incident",
    "cyber hamla": "cyber incident",
    "cyber hadsa": "cyber incident",
    "ghatna": "incident",
    "hadsa": "incident",
    "hamla": "incident",
    "suchna": "reporting",
    "soochana": "reporting",
    "data chori": "confirmed data exfiltration",
    "data leak": "confirmed data exfiltration",
    "anivarya": "mandatory",
    "zaroori": "mandatory",
    "jaruri": "mandatory",

    # --- General banking & regulatory vocabulary ---
    "कम से कम": "minimum",
    "न्यूनतम": "minimum",
    "मिनिमम": "minimum",
    "निचली सीमा": "floor",
    "ज्यादा से ज्यादा": "maximum",
    "अधिक से अधिक": "maximum",
    "अधिकतम": "maximum",
    "मैक्सिमम": "maximum",
    "ऊपरी सीमा": "ceiling",
    "समय सीमा": "window",
    "समयसीमा": "window",
    "अवधि": "window",
    "सीमाएं": "limit",
    "सीमाओं": "limit",
    "सीमाएँ": "limit",
    "सीमा": "limit",
    "हद": "limit",
    "लिमिट": "limit",
    "अनुपात": "ratio",
    "रेशियो": "ratio",
    "आवंटन": "allocation",
    "आबंटन": "allocation",
    "हिस्सा": "share",
    "जोखिम": "risk",
    "भार": "weight",
    "वजन": "weight",
    "ऋण": "loan",
    "कर्ज": "loan",
    "कर्जा": "loan",
    "उधार": "lending",
    "लोन": "loan",
    "टियर": "tier",
    "स्लैब": "slab",
    "दिनों": "days",
    "दिनो": "days",
    "दिन": "days",
    "दिवस": "days",
    "घंटों": "hours",
    "घंटो": "hours",
    "घंटे": "hours",
    "घंटा": "hours",
    "महीनों": "months",
    "महीनो": "months",
    "महीने": "months",
    "महीना": "months",
    "माह": "months",
    "रुपये": "INR",
    "रुपए": "INR",
    "रुपया": "INR",
    "लाख": "lakh",
    "कम": "minimum",
    "kam se kam": "minimum",
    "kam-se-kam": "minimum",
    "nyuntam": "minimum",
    "zyada se zyada": "maximum",
    "jyada se jyada": "maximum",
    "jada se jada": "maximum",
    "adhiktam": "maximum",
    "samay seema": "window",
    "samay sima": "window",
    "avadhi": "window",
    "avdhi": "window",
    "seema": "limit",
    "sima": "limit",
    "had": "limit",
    "hadd": "limit",
    "anupat": "ratio",
    "anupaat": "ratio",
    "aavantan": "allocation",
    "avantan": "allocation",
    "hissa": "share",
    "jokhim": "risk",
    "bhar": "weight",
    "bhaar": "weight",
    "rin": "loan",
    "karz": "loan",
    "karj": "loan",
    "karja": "loan",
    "udhar": "lending",
    "udhari": "lending",
    "dinon": "days",
    "dino": "days",
    "din": "days",
    "ghanton": "hours",
    "ghanto": "hours",
    "ghante": "hours",
    "ghanta": "hours",
    "mahinon": "months",
    "mahino": "months",
    "mahine": "months",
    "mahina": "months",
    "maah": "months",
    "rupaye": "INR",

    # --- Temporal / filler / grammar words (dropped so they do not hurt coverage) ---
    "के अनुसार": "",
    "के तहत": "",
    "के बारे में": "",
    "के लिए": "",
    "की स्थिति में": "",
    "वर्तमान में": "",
    "वर्तमान": "",
    "मौजूदा": "",
    "अभी की": "",
    "अभी का": "",
    "अभी": "",
    "फिलहाल": "",
    "ताजा": "",
    "नया": "",
    "नई": "",
    "नए": "",
    "पुराना": "",
    "पुरानी": "",
    "पुराने": "",
    "पहले": "",
    "बाद": "",
    "कितना है": "",
    "कितनी है": "",
    "कितने हैं": "",
    "कितने": "",
    "कितना": "",
    "कितनी": "",
    "क्या है": "",
    "क्या हैं": "",
    "क्या था": "",
    "क्या थी": "",
    "क्या थे": "",
    "क्या होगा": "",
    "क्या होगी": "",
    "क्या": "",
    "कौन सा": "",
    "कौन सी": "",
    "कौनसा": "",
    "कौनसी": "",
    "कौन": "",
    "कब तक": "",
    "कब": "",
    "कैसे": "",
    "कहाँ": "",
    "कहा": "",
    "बताइए": "",
    "बताएं": "",
    "बताये": "",
    "बताओ": "",
    "कृपया": "",
    "चाहिए": "",
    "होता है": "",
    "होती है": "",
    "होते हैं": "",
    "होता": "",
    "होती": "",
    "होते": "",
    "होना": "",
    "होगा": "",
    "होगी": "",
    "होंगे": "",
    "सकता है": "",
    "सकती है": "",
    "सकते हैं": "",
    "सकता": "",
    "सकती": "",
    "सकते": "",
    "करना": "",
    "करनी": "",
    "करने": "",
    "किया": "",
    "गया": "",
    "गई": "",
    "जाता": "",
    "जाती": "",
    "रखने": "",
    "रखना": "",
    "देने": "",
    "देना": "",
    "लेने": "",
    "लेना": "",
    "पड़ता": "",
    "पडता": "",
    "लगता": "",
    "लगती": "",
    "वाला": "",
    "वाली": "",
    "वाले": "",
    "नियम": "",
    "नियमों": "",
    "परिपत्र": "",
    "सर्कुलर": "",
    "मानदंड": "",
    "राशि": "",
    "रकम": "",
    "पैसा": "",
    "पैसे": "",
    "प्रतिशत": "",
    "फीसदी": "",
    "तक": "",
    "में": "",
    "पर": "",
    "से": "",
    "को": "",
    "का": "",
    "की": "",
    "के": "",
    "ने": "",
    "और": "",
    "या": "",
    "भी": "",
    "ही": "",
    "तो": "",
    "एक": "",
    "यह": "",
    "वह": "",
    "इस": "",
    "उस": "",
    "है": "",
    "हैं": "",
    "था": "",
    "थी": "",
    "थे": "",
    "जी": "",
    "ke anusar": "",
    "ke tahat": "",
    "ke bare mein": "",
    "ke baare mein": "",
    "ke liye": "",
    "vartaman mein": "",
    "vartamaan mein": "",
    "vartaman": "",
    "vartamaan": "",
    "abhi ki": "",
    "abhi ka": "",
    "abhi": "",
    "filhal": "",
    "purana": "",
    "purani": "",
    "naya": "",
    "nayi": "",
    "pehle": "",
    "pahle": "",
    "baad": "",
    "kitna hai": "",
    "kitni hai": "",
    "kitne hain": "",
    "kitna": "",
    "kitni": "",
    "kitne": "",
    "kya hai": "",
    "kya hain": "",
    "kya tha": "",
    "kya thi": "",
    "kya": "",
    "kaunsa": "",
    "konsa": "",
    "kaun": "",
    "kab tak": "",
    "kab": "",
    "kaise": "",
    "kahan": "",
    "bataiye": "",
    "batayein": "",
    "bataye": "",
    "batao": "",
    "kripya": "",
    "kripaya": "",
    "chahiye": "",
    "chaahiye": "",
    "hota hai": "",
    "hoti hai": "",
    "hote hain": "",
    "hota": "",
    "hoti": "",
    "hote": "",
    "hona": "",
    "sakta": "",
    "sakti": "",
    "sakte": "",
    "wala": "",
    "wali": "",
    "wale": "",
    "niyam": "",
    "paripatra": "",
    "rashi": "",
    "rakam": "",
    "paisa": "",
    "paise": "",
    "pratishat": "",
    "feesadi": "",
    "fisadi": "",
    "samay": "",
    "liye": "",
    "mein": "",
    "tak": "",
    "par": "",
    "hai": "",
    "hain": "",
    "tha": "",
    "thi": "",
    "ka": "",
    "ki": "",
    "ke": "",
    "ko": "",
    "se": "",
}


def _build_glossary() -> tuple[dict[str, str], re.Pattern[str]]:
    normalized: dict[str, str] = {}
    for raw_k, val in _RAW_GLOSSARY.items():
        key = _strip_nukta(raw_k).lower() if _DEVANAGARI_RE.search(raw_k) else raw_k.lower()
        normalized[key] = val

    dev_keys: list[str] = []
    lat_keys: list[str] = []
    for key in sorted(normalized.keys(), key=len, reverse=True):
        if _DEVANAGARI_RE.search(key):
            dev_keys.append(re.escape(key))
        else:
            lat_keys.append(re.escape(key))

    branches: list[str] = []
    if dev_keys:
        branches.append(r"(?<![\u0900-\u097F])(?:" + "|".join(dev_keys) + r")(?![\u0900-\u097F])")
    if lat_keys:
        branches.append(r"(?<![A-Za-z0-9])(?:" + "|".join(lat_keys) + r")(?![A-Za-z0-9])")

    pattern = re.compile("|".join(branches), re.IGNORECASE)
    return normalized, pattern


_GLOSSARY, _GLOSSARY_RE = _build_glossary()


def _detect_language(question: str) -> str:
    if _DEVANAGARI_RE.search(question):
        return "hi"
    lowered = question.lower()
    for phrase in _HINGLISH_PHRASE_MARKERS:
        if re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", lowered):
            return "hinglish"
    tokens = re.findall(r"[a-z]+", lowered)
    if any(tok in _HINGLISH_MARKERS for tok in tokens):
        return "hinglish"
    return "en"


def _extract_hindi_date(text: str) -> tuple[str | None, str]:
    """Extract an as-of date from normalized Hindi/Hinglish text and remove it."""
    # 1. ISO YYYY-MM-DD
    m = _ISO_DATE_RE.search(text)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            cleaned = text[: m.start()] + " " + text[m.end() :]
            return d.isoformat(), cleaned
        except ValueError:
            pass

    # 2. DD Month YYYY
    m = _DMY_MONTH_RE.search(text)
    if m:
        month_num = _MONTH_MAP.get(m.group(2).lower())
        if month_num:
            try:
                d = date(int(m.group(3)), month_num, int(m.group(1)))
                cleaned = text[: m.start()] + " " + text[m.end() :]
                return d.isoformat(), cleaned
            except ValueError:
                pass

    # 3. Month DD, YYYY
    m = _MDY_MONTH_RE.search(text)
    if m:
        month_num = _MONTH_MAP.get(m.group(1).lower())
        if month_num:
            try:
                d = date(int(m.group(3)), month_num, int(m.group(2)))
                cleaned = text[: m.start()] + " " + text[m.end() :]
                return d.isoformat(), cleaned
            except ValueError:
                pass

    # 4. DD/MM/YYYY or DD-MM-YYYY or DD.MM.YYYY
    m = _DMY_NUM_RE.search(text)
    if m:
        try:
            d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            cleaned = text[: m.start()] + " " + text[m.end() :]
            return d.isoformat(), cleaned
        except ValueError:
            pass

    return None, text


def _dedupe_adjacent_words(text: str) -> str:
    words = text.split()
    out: list[str] = []
    for w in words:
        if out and out[-1].lower() == w.lower():
            continue
        out.append(w)
    return " ".join(out)


# ---------------------------------------------------------------------------
# General Devanagari -> English phonetic sound matcher (vocabulary built once)
# ---------------------------------------------------------------------------

_VOWELS: frozenset[str] = frozenset("aeiou")

_DEV_CONSONANTS: dict[str, str] = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n",
    "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n",
    "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m",
    "य": "i", "र": "r", "ऱ": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "s", "ष": "s", "स": "s", "ह": "h",
}

_DEV_INDEP_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ए": "e", "ऐ": "e", "ऍ": "e", "ऎ": "e", "ओ": "o", "औ": "o", "ऑ": "o", "ऒ": "o",
}

_DEV_MATRAS: dict[str, str] = {
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "e", "ॅ": "e", "ॆ": "e", "ो": "o", "ौ": "o", "ॉ": "o", "ॊ": "o",
}

_DEV_HALANT = "्"

# Common English stopwords and pure acronyms excluded from phonetic matching
# so short Hindi words never falsely match function words or letter-spelled acronyms.
_VOCAB_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "has", "his", "how", "its", "may",
        "new", "now", "old", "see", "two", "way", "who", "did", "get", "let",
        "put", "say", "she", "too", "use", "this", "that", "with", "from",
        "they", "will", "have", "been", "were", "what", "when", "your", "than",
        "then", "them", "some", "into", "such", "also", "only", "each", "more",
        "most", "very", "must", "shall", "under", "within", "across", "above",
        "below", "prior", "next", "bir", "rir", "cir", "mfc", "mfca",
        "circulator", "fictional", "synthetic", "markdown", "no", "of", "in",
        "to", "on", "by", "as", "be", "up", "at", "or", "an", "if", "is", "it",
        "we", "us", "me", "my", "so", "do", "go", "he", "hi", "ok", "per",
        "via", "non", "pre", "sub", "mid", "kyc", "lcr", "dti", "sla", "qr",
        "inr", "usd",
    }
)

# Common English banking / regulatory vocabulary beyond the circular text.
_COMMON_BANKING_WORDS: frozenset[str] = frozenset(
    {
        "processing", "account", "accounts", "interest", "charge", "charges",
        "fine", "fines", "report", "reports", "check", "cheque", "transfer",
        "transfers", "withdraw", "withdrawal", "withdrawals", "savings",
        "current", "fixed", "recurring", "amount", "period", "time", "value",
        "percent", "percentage", "total", "net", "gross", "default", "fraud",
        "security", "liability", "equity", "reserve", "reserves", "provision",
        "provisions", "provisioning", "maturity", "tenure", "repayment",
        "installment", "draft", "nominee", "passbook", "statement",
        "commission", "brokerage", "discount", "rebate", "waiver", "exemption",
        "eligibility", "criteria", "guideline", "guidelines", "instruction",
        "instructions", "order", "notice", "amendment", "revision",
        "supersede", "superseded", "repeal", "repealed", "active", "valid",
        "expiry", "renewal", "closure", "freeze", "block", "claim", "claims",
        "refund", "reversal", "chargeback", "clearing", "overdraft",
        "mortgage", "guarantee", "guarantor", "sanction", "disbursement",
        "disbursal", "recovery", "restructuring", "moratorium", "prepayment",
        "foreclosure", "documentation", "valuation", "rating", "score",
        "bureau", "repo", "yield", "coupon", "redemption", "debenture",
        "treasury", "forex", "remit", "remitter", "beneficiary", "export",
        "import", "invoice", "bill", "custody", "depository", "demat",
        "mutual", "fund", "portfolio", "leverage", "solvency", "basel",
        "stress", "cybersecurity", "phishing", "malware", "ransomware",
        "breach", "downtime", "backup", "encryption", "authentication",
        "authorization", "token", "prepaid", "acquirer", "network", "gateway",
        "aggregator", "terminal", "ombudsman", "nodal", "arbitration",
        "mediation", "auditor", "committee", "director", "annexure",
        "appendix", "clause", "section", "paragraph", "slabs", "tiers",
        "limits", "caps", "fees", "rates", "rate", "tariff", "quota", "target",
        "average", "weekly", "fortnightly", "yearly", "intraday", "domestic",
        "international", "foreign", "local", "urban", "metro", "currency",
        "premium", "commercial", "institutional", "individual", "business",
        "lender", "climate", "sustainable", "renewable", "solar", "energy",
        "travel", "gift", "investment", "property", "housing", "vehicle",
        "gold", "agriculture", "crop", "term", "demand", "receivables",
        "optional", "voluntary", "external", "independent", "outsourcing",
        "vendor", "special", "basic", "partial", "mini", "online", "offline",
        "mobile", "internet", "electronic", "paper", "physical", "manual",
        "automated", "pending", "settled", "fraudulent", "suspicious", "event",
        "alert", "critical", "major", "moderate", "bank", "banks", "banking",
        "finance", "customers", "wallets", "merchants", "grievances",
        "complaints", "penalties", "bonds", "projects", "incidents", "filings",
        "remittances", "transactions", "balances", "cards", "authorities",
        "entities", "policies", "agencies", "days", "hours", "months", "years",
        "weeks", "rupee", "rupees", "dollar", "dollars", "crore", "crores",
        "basis", "points", "register", "registered", "registration",
        "approval", "approved", "reject", "rejected", "limit", "slab", "tier",
        "band", "threshold", "benchmark", "channel", "dashboard", "directive",
        "issuer", "norm", "officer", "pack", "rule", "update",
    }
)

# Hindi grammatical / polite / auxiliary filler words dropped only when they
# do not match the phrase list or any English circular vocabulary word.
_HINDI_FILLER_WORDS: frozenset[str] = frozenset(
    {
        "क्यों", "किसे", "किसका", "किसकी", "किसके", "किस", "जिसका", "जिसकी",
        "जिसके", "जिसे", "जो", "जब", "तब", "जहां", "जहाँ", "वहां", "वहाँ",
        "यहां", "यहाँ", "तुरंत", "अनुसार", "तहत", "द्वारा", "लिए", "बारे",
        "साथ", "बिना", "बीच", "अंदर", "बाहर", "ऊपर", "नीचे", "अलावा", "बजाय",
        "प्रति", "हर", "सब", "सभी", "कोई", "कुछ", "बहुत", "अधिक", "ज्यादा",
        "पूरा", "पूरी", "पूरे", "अपना", "अपनी", "अपने", "हमारा", "हमारी",
        "हमारे", "आपका", "आपकी", "आपके", "उनका", "उनकी", "उनके", "मेरा",
        "मेरी", "मेरे", "मैं", "हम", "आप", "तुम", "वे", "ये", "इन्हें",
        "उन्हें", "मुझे", "हमें", "आपको", "नहीं", "ना", "मत", "अगर", "यदि",
        "लेकिन", "परंतु", "मगर", "क्योंकि", "इसलिए", "ताकि", "यानी", "अर्थात",
        "आदि", "इत्यादि", "जैसे", "जैसा", "जैसी", "तरह", "प्रकार", "रूप",
        "तौर", "संदर्भ", "संबंध", "संबंधित", "संबंधी", "अंतर्गत", "मुताबिक",
        "हिसाब", "जरिए", "माध्यम", "जरा", "प्लीज", "बताना", "बताइये",
        "बतायें", "जानना", "जानकारी", "चाहता", "चाहती", "चाहते", "दीजिए",
        "दीजिये", "दें", "दो", "ले", "लें", "कर", "करें", "करो", "करता",
        "करती", "करते", "किए", "किये", "कीजिए", "कीजिये", "हो", "हों",
        "हुआ", "हुई", "हुए", "रहा", "रही", "रहे", "गए", "गये", "जा", "जाए",
        "जाएं", "जाये", "जाते", "जाना", "सके", "सकें", "पाता", "पाती", "पाते",
        "पड़ेगा", "पडेगा", "पड़ती", "पडती", "पड़ते", "पडते", "लगेगा", "लगते",
        "रखा", "रखी", "रखे", "दिया", "दी", "दिए", "लिया", "ली", "आता", "आती",
        "आते", "आया", "आई", "आए", "मिलता", "मिलती", "मिलते", "मिला", "मिली",
        "मिले", "बनता", "बनती", "बनते", "बना", "बनी", "बने", "लगा", "लगी",
        "लगे", "माना", "मानी", "माने", "तय", "निर्धारित", "लागू", "उपलब्ध",
        "मौजूद", "स्थित", "शामिल", "सही", "ठीक", "पता", "सवाल", "प्रश्न",
        "उत्तर", "जवाब", "वक्त", "समय", "मामले", "मामला", "बात", "चीज",
    }
)


def _singularize_vocab(word: str) -> str:
    if len(word) <= 4 or not word.isascii() or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes", "sses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "eas")):
        return word[:-1]
    return word


def devanagari_sound_key(word: str) -> str:
    """Turn a Devanagari word into a rough canonical Latin sound key."""
    w = _strip_nukta(word)
    out: list[str] = []
    i, n = 0, len(w)
    while i < n:
        ch = w[i]
        if ch in _DEV_CONSONANTS:
            out.append(_DEV_CONSONANTS[ch])
            if i + 1 < n and w[i + 1] == _DEV_HALANT:
                i += 2
                continue
            if i + 1 < n and w[i + 1] in _DEV_MATRAS:
                out.append(_DEV_MATRAS[w[i + 1]])
                i += 2
                continue
            if i + 1 < n and (
                w[i + 1] in _DEV_CONSONANTS
                or w[i + 1] in _DEV_INDEP_VOWELS
                or w[i + 1] in "ंँः"
            ):
                out.append("a")
            i += 1
        elif ch in _DEV_INDEP_VOWELS:
            out.append(_DEV_INDEP_VOWELS[ch])
            i += 1
        elif ch in "ंँ":
            out.append("n")
            i += 1
        elif ch == "ः":
            out.append("h")
            i += 1
        else:
            i += 1
    s = "".join(out)
    s = re.sub(r"m([pbf])", r"n\1", s)
    s = re.sub(r"(.)\1+", r"\1", s)
    return s


def english_sound_key(word: str) -> str:
    """Turn an English word into the same canonical Latin sound key."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    w = re.sub(r"^(?:kn|gn)", "n", w)
    w = re.sub(r"^wr", "r", w)
    w = re.sub(r"^ps", "s", w)
    w = re.sub(r"^wh", "v", w)
    w = w.replace("eigh", "e").replace("igh", "ai").replace("ough", "o")
    w = w.replace("tch", "C").replace("ch", "C").replace("dge", "j")
    w = re.sub(r"(?:tion|sion|cion)", "san", w)
    w = re.sub(r"(?:tial|cial)", "sal", w)
    w = re.sub(r"(?:tious|cious)", "sas", w)
    w = w.replace("tio", "sio")
    w = re.sub(r"[sz]ure$", "jar", w)
    w = re.sub(r"ture$", "car", w)
    w = re.sub(r"(?<=[aei])du(?=[a-z])", "ju", w)
    w = w.replace("ph", "f").replace("sh", "s").replace("th", "t")
    w = w.replace("ck", "k").replace("qu", "kv")
    w = re.sub(r"que$", "k", w)
    w = w.replace("x", "ks").replace("bt", "t")
    w = re.sub(r"ew$", "iu", w)
    w = re.sub(r"ow$", "o", w)
    w = w.replace("aw", "o").replace("au", "o").replace("ou", "au")
    w = re.sub(r"ce$", "s", w)
    w = re.sub(r"ge$", "j", w)
    w = re.sub(r"c(?=[eiy])", "s", w)
    w = w.replace("c", "k").replace("C", "c")
    w = re.sub(r"g(?=[eiy])(?!et$)", "j", w)
    w = w.replace("q", "k").replace("w", "v").replace("z", "j").replace("y", "i")
    w = (
        w.replace("ee", "i")
        .replace("ea", "i")
        .replace("ie", "i")
        .replace("ei", "i")
        .replace("oo", "u")
    )
    if len(w) > 3 and w.endswith("e") and not w.endswith(("oe", "ue")):
        w = w[:-1]
    w = re.sub(r"([^aeiou td])ed$", r"\1d", w)
    w = re.sub(r"m([pbf])", r"n\1", w)
    w = re.sub(r"(.)\1+", r"\1", w)
    return w


def _consonant_skeleton(sound_key: str) -> str:
    if not sound_key:
        return ""
    cons = "".join(ch for ch in sound_key if ch not in _VOWELS)
    return ("^" if sound_key[0] in _VOWELS else "") + cons


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in _VOWELS and b in _VOWELS:
        if (a in "aei" and b in "aei") or (a in "ou" and b in "ou"):
            return 0.22
        if a == "a" or b == "a":
            return 0.32
        return 0.45
    if (a == "s" and b == "j") or (a == "j" and b == "s"):
        return 0.2
    return 1.0


def _ins_del_cost(ch: str, is_initial: bool = False) -> float:
    if ch in _VOWELS:
        return 0.35
    if ch == "h" and not is_initial:
        return 0.45
    return 1.0


def _weighted_edit_distance(s1: str, s2: str) -> float:
    m, n = len(s1), len(s2)
    prev = [0.0] * (n + 1)
    for j in range(1, n + 1):
        prev[j] = prev[j - 1] + _ins_del_cost(s2[j - 1], j == 1)
    for i in range(1, m + 1):
        curr = [prev[0] + _ins_del_cost(s1[i - 1], i == 1)] + [0.0] * n
        c1 = s1[i - 1]
        for j in range(1, n + 1):
            c2 = s2[j - 1]
            curr[j] = min(
                prev[j] + _ins_del_cost(c1, i == 1),
                curr[j - 1] + _ins_del_cost(c2, j == 1),
                prev[j - 1] + _sub_cost(c1, c2),
            )
        prev = curr
    d = prev[n]
    if s1 and s2 and s1[0] not in _VOWELS and s2[0] not in _VOWELS and s1[0] != s2[0]:
        if {s1[0], s2[0]} != {"s", "j"}:
            d += 0.5
    return d


def _consonant_distance(c1: str, c2: str) -> float:
    m, n = len(c1), len(c2)
    prev = [0.0] * (n + 1)
    for j in range(1, n + 1):
        prev[j] = prev[j - 1] + (0.45 if c2[j - 1] == "h" and j > 1 else 1.0)
    for i in range(1, m + 1):
        curr = [prev[0] + (0.45 if c1[i - 1] == "h" and i > 1 else 1.0)] + [0.0] * n
        for j in range(1, n + 1):
            sc = (
                0.0
                if c1[i - 1] == c2[j - 1]
                else (0.2 if {c1[i - 1], c2[j - 1]} == {"s", "j"} else 1.0)
            )
            curr[j] = min(
                prev[j] + (0.45 if c1[i - 1] == "h" and i > 1 else 1.0),
                curr[j - 1] + (0.45 if c2[j - 1] == "h" and j > 1 else 1.0),
                prev[j - 1] + sc,
            )
        prev = curr
    return prev[n]


@lru_cache(maxsize=1)
def _load_sound_vocab() -> tuple[tuple[str, str, str, bool], ...]:
    """Build the circular + banking English sound-key vocabulary once."""
    repo_root = Path(__file__).resolve().parents[2]
    corpus_words: set[str] = set()
    raw_texts: list[str] = []

    corpus_path = repo_root / "synth_corpus" / "corpus.json"
    if corpus_path.is_file():
        try:
            corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
            for page in corpus_data.get("pages", ()):
                if isinstance(page, dict) and page.get("markdown"):
                    raw_texts.append(str(page["markdown"]))
            for circ in corpus_data.get("circulars", ()):
                if isinstance(circ, dict) and circ.get("subject"):
                    raw_texts.append(str(circ["subject"]))
        except (OSError, ValueError):
            pass

    cache_path = repo_root / "cache" / "recorded_cache.json"
    if cache_path.is_file():
        try:
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            patram_pages = cache_data.get("readers", {}).get("patram_markdown", {})
            if isinstance(patram_pages, dict):
                for entry in patram_pages.values():
                    if isinstance(entry, dict) and entry.get("text"):
                        raw_texts.append(str(entry["text"]))
        except (OSError, ValueError):
            pass

    token_re = re.compile(r"[A-Za-z][A-Za-z-]*[A-Za-z]|[A-Za-z]{2,}")
    for text in raw_texts:
        for tok in token_re.findall(text):
            w = tok.lower().strip("-")
            if len(w) >= 3 and w not in _VOCAB_STOPWORDS:
                corpus_words.add(w)
                sing = _singularize_vocab(w)
                if len(sing) >= 3 and sing not in _VOCAB_STOPWORDS:
                    corpus_words.add(sing)
            if "-" in w:
                for part in w.split("-"):
                    if len(part) >= 3 and part not in _VOCAB_STOPWORDS:
                        corpus_words.add(part)
                        sing = _singularize_vocab(part)
                        if len(sing) >= 3 and sing not in _VOCAB_STOPWORDS:
                            corpus_words.add(sing)

    all_words = corpus_words | _COMMON_BANKING_WORDS
    entries: list[tuple[str, str, str, bool]] = []
    for w in sorted(all_words):
        ek = english_sound_key(w)
        if len(ek) >= 2:
            entries.append((w, ek, _consonant_skeleton(ek), w in corpus_words))
    return tuple(entries)


def _match_sound_key(dk: str, *, strict: bool = False) -> tuple[str, float, float] | None:
    """Return ``(english_word, dist, sim)`` if ``dk`` has one clear best match."""
    if len(dk) < 2:
        return None
    dc = _consonant_skeleton(dk)
    vocab = _load_sound_vocab()
    scored: list[tuple[float, float, float, str]] = []

    for w, ek, ec, in_corpus in vocab:
        if abs(len(dk) - len(ek)) > max(3, len(dk) // 2):
            continue
        cd = _consonant_distance(dc, ec)
        max_c = max(len(dc), len(ec), 1)
        if max_c <= 3 and cd > 0.25:
            continue
        if max_c == 4 and cd > 0.5:
            continue
        if max_c >= 5 and cd > max(1.05, 0.24 * max_c):
            continue

        d = _weighted_edit_distance(dk, ek)
        norm_len = max(len(dk), len(ek))
        sim = 1.0 - d / norm_len

        if strict:
            if norm_len <= 4 and sim < 0.85:
                continue
            if norm_len > 4 and sim < 0.82:
                continue
        else:
            if norm_len <= 3:
                if d > 0.35:
                    continue
            elif norm_len == 4:
                if sim < 0.84:
                    continue
            elif norm_len <= 6:
                if sim < 0.78:
                    continue
            else:
                if sim < 0.75:
                    continue

        rank_score = d - (0.02 if in_corpus else 0.0)
        scored.append((rank_score, d, sim, w))

    if not scored:
        return None
    scored.sort()
    _best_r, best_d, best_sim, best_w = scored[0]

    for _r, d, _sim, w in scored[1:]:
        if (
            _singularize_vocab(w) == _singularize_vocab(best_w)
            or w.replace("-", "") == best_w.replace("-", "")
        ):
            continue
        if best_d > 0.35 and (d - best_d) < 0.15:
            return None
        break

    return best_w, best_d, best_sim


_DEV_PLURAL_RULES: tuple[tuple[str, str], ...] = (
    ("ियों", "ी"),
    ("ों", ""),
    ("ओं", ""),
    ("ें", ""),
    ("एं", ""),
    ("एँ", ""),
    ("यों", ""),
    ("ीज", "ी"),
    ("ीस", "ी"),
    ("ेज", ""),
    ("ेस", ""),
    ("्स", ""),
    ("स", ""),
    ("ज", ""),
)


def _dev_consonant_count(word: str) -> int:
    return sum(1 for ch in word if ch in _DEV_CONSONANTS)


def _split_devanagari_clusters(word: str) -> list[int]:
    """Return valid split indices between Devanagari grapheme clusters."""
    indices: list[int] = []
    n = len(word)
    for i in range(1, n):
        ch = word[i]
        if (ch in _DEV_CONSONANTS or ch in _DEV_INDEP_VOWELS) and word[i - 1] != _DEV_HALANT:
            indices.append(i)
    return indices


def _match_devanagari_part(part: str, *, strict: bool = False) -> tuple[str, float, float] | None:
    norm = _strip_nukta(part)
    if norm in _GLOSSARY:
        repl = _GLOSSARY[norm]
        if repl:
            return repl, 0.0, 1.0
    dk = devanagari_sound_key(norm)
    return _match_sound_key(dk, strict=strict)


def match_devanagari_word(word: str) -> str | None:
    """Match a single untranslated Devanagari word to an English vocabulary word."""
    norm = _strip_nukta(word).strip("-")
    if not norm or not _DEVANAGARI_RE.search(norm):
        return None

    # 1. Direct match on full word (handles hyphenated compounds too)
    dk = devanagari_sound_key(norm)
    direct = _match_sound_key(dk)
    if direct is not None and direct[1] <= 0.35:
        return direct[0]

    # 2. Try stripping Hindi oblique/plural or transliterated English plural endings
    best_plural: tuple[float, str] | None = None
    for suffix, repl in _DEV_PLURAL_RULES:
        if norm.endswith(suffix) and len(norm) > len(suffix):
            stem = norm[: -len(suffix)] + repl
            min_cons = 3 if suffix in {"स", "ज"} else 2
            if _dev_consonant_count(stem) < min_cons:
                continue
            res = _match_sound_key(devanagari_sound_key(stem), strict=True)
            if res is not None:
                w, d, _sim = res
                if d <= 0.7 and (best_plural is None or d < best_plural[0]):
                    best_plural = (d, w)

    if direct is not None and (best_plural is None or direct[1] <= best_plural[0]):
        return direct[0]
    if best_plural is not None:
        return best_plural[1]

    # 3. Hyphenated Devanagari word -> match each part
    if "-" in norm:
        parts = [p for p in norm.split("-") if p]
        if len(parts) >= 2:
            matched_parts: list[str] = []
            for p in parts:
                mp = _match_devanagari_part(p, strict=True)
                if mp is None:
                    matched_parts = []
                    break
                matched_parts.append(mp[0])
            if matched_parts:
                return _dedupe_adjacent_words(" ".join(matched_parts))

    # 4. Joined Devanagari word -> split into two English/glossary words
    if _dev_consonant_count(norm) >= 4:
        best_split: tuple[float, str] | None = None
        for idx in _split_devanagari_clusters(norm):
            left, right = norm[:idx], norm[idx:]
            if _dev_consonant_count(left) < 2 or _dev_consonant_count(right) < 2:
                continue
            ml = _match_devanagari_part(left, strict=True)
            if ml is None:
                continue
            mr = _match_devanagari_part(right, strict=True)
            if mr is None:
                continue
            score = ml[1] + mr[1]
            if best_split is None or score < best_split[0]:
                best_split = (score, _dedupe_adjacent_words(f"{ml[0]} {mr[0]}"))
        if best_split is not None:
            return best_split[1]

    return None


def _translate_remaining_devanagari(text: str) -> str:
    """Translate remaining Devanagari tokens via sound matching, or drop fillers."""
    if not _DEVANAGARI_RE.search(text):
        return text

    tokens = text.split()
    out: list[str] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if not _DEVANAGARI_RE.search(tok):
            out.append(tok)
            i += 1
            continue

        # Try joining two adjacent Devanagari words (e.g. "ओवर नाइट" -> "overnight")
        if i + 1 < n and _DEVANAGARI_RE.search(tokens[i + 1]):
            next_tok = tokens[i + 1]
            joined = _strip_nukta(tok + next_tok)
            joined_match = _match_sound_key(devanagari_sound_key(joined), strict=True)
            if joined_match is not None:
                jw, jd, jsim = joined_match
                m1 = _match_sound_key(devanagari_sound_key(tok))
                m2 = _match_sound_key(devanagari_sound_key(next_tok))
                one_unmatched = (
                    m1 is None or m2 is None or m1[2] < 0.88 or m2[2] < 0.88
                )
                if ("-" in jw or one_unmatched) and jd <= 1.0 and jsim >= 0.82:
                    out.append(jw)
                    i += 2
                    continue

        matched = match_devanagari_word(tok)
        if matched is not None:
            out.append(matched)
        else:
            cleaned = _strip_nukta(tok).strip("-")
            if cleaned not in _HINDI_FILLER_WORDS:
                out.append(tok)
        i += 1

    return " ".join(out)


def to_english_query(question: str) -> tuple[str, str]:
    """Translate a Hindi or Hinglish question into an English search query.

    Returns ``(english_query, language)`` where ``language`` is ``"en"``,
    ``"hi"``, or ``"hinglish"``. English questions are returned unchanged.
    """
    if not question:
        return question, "en"

    language = _detect_language(question)
    if language == "en":
        return question, "en"

    # Normalize Devanagari digits (०-९ -> 0-9) and nukta variants
    working = question.translate(_DEVANAGARI_DIGITS)
    if language == "hi":
        working = _strip_nukta(working)

    # Replace Devanagari sentence-end punctuation
    working = working.replace("।", " ").replace("॥", " ")

    # Extract as-of date if present
    iso_date, working = _extract_hindi_date(working)

    # Detect "what changed" intent before general phrase replacement
    is_what_changed = False
    if _WHAT_CHANGED_RE.search(working):
        is_what_changed = True
        working = _WHAT_CHANGED_RE.sub(" ", working)

    # Single-pass longest-phrase-first glossary translation
    def _replace(match: re.Match[str]) -> str:
        key = match.group(0).lower()
        repl = _GLOSSARY.get(key, "")
        return f" {repl} " if repl else " "

    translated = _GLOSSARY_RE.sub(_replace, working)

    # Strip stray question/sentence punctuation before sound matching
    translated = re.sub(r"[?!,;()\"'“”‘’]+", " ", translated)

    # General sound match for any Devanagari words left after the phrase list
    if language == "hi" and _DEVANAGARI_RE.search(translated):
        translated = _translate_remaining_devanagari(translated)

    translated = re.sub(r"\s+", " ", translated).strip()
    translated = _dedupe_adjacent_words(translated)

    # Assemble clean English question form
    if is_what_changed:
        body = f"What changed for {translated}" if translated else "What changed"
    elif translated:
        if re.match(r"^(?:what|which|how|when|where|who|is|are|was|were)\b", translated, re.IGNORECASE):
            body = translated
        else:
            body = f"What is {translated}"
    else:
        body = ""

    if iso_date:
        english_query = f"As of {iso_date}, {body}?" if body else f"As of {iso_date}?"
    else:
        english_query = f"{body}?" if body else ""

    return english_query, language

"""Match an everyday question to the name a rule has on the page.

People ask "how much cash can a village branch keep overnight?". The circular calls it the "Rural
Branch Overnight Cash Retention Limit". The rule names come from Patram's readings. Every subject
word in the question must fit the name, directly or through the short word list below, so a question
about something else is left alone. The demo shows the name it settled on.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable
from datetime import date

_NAME_RE = re.compile(r"(?:comply with|maintain) the ([A-Z][^:\n]*?)(?::|\s(?=\d|T\+|[A-Z]{3} \d))")
_WORD_RE = re.compile(r"[a-z]{3,}")
_CHANGED_RE = re.compile(r"\bchang(?:e|ed|es)\b|\breplaced\b", re.IGNORECASE)
_PERIOD_RE = re.compile(r"\b(?:in|during)\s+(?:([a-z]{3,9})\s+)?(20\d\d)\b", re.IGNORECASE)
_PER_DAY_RE = re.compile(r"\bper[- ]day\b|\beach day\b|\ba day\b", re.IGNORECASE)
_TELL_ME_RE = re.compile(r"\b(?:tell|give|show) (?:me|us)\b", re.IGNORECASE)
_MONTHS = {name.lower(): number for number, name in enumerate(calendar.month_name) if name}

# Words that carry no subject of their own.
_IGNORED = frozenset(
    """
    about accounts all allowed amount and any apply are ask bank banks before can change changed changes circular
    company could extra needed quickly regulator current currently day days did does entities entity for from get give given had happens has have how
    into its kyc latest let limit many max maximum may mean minimum money most much must need new now old one over
    people per person please present regulated required requirement right rule rules say should show since some
    someone take than that the their them then there these they this today under until upto user users
    value was were what when where which who will with would you your
    """.split()
)
# Words that help choose between names but need not appear in one.
_HINTS = {
    "time": ("windo", "deadl"), "long": ("windo", "deadl"), "soon": ("windo", "deadl"), "fast": ("windo", "deadl"), "deadline": ("windo", "deadl"),
    "hours": ("windo",), "ratio": ("ratio",), "often": ("frequ",), "mandatory": ("manda",), "cap": ("cap",),
    "ceiling": ("ceili",), "single": ("per",), "standard": ("stand",),
}
# Everyday word -> beginnings of the words circulars use for it.
_SAME_AS = {
    "keep": ("reten",), "hold": ("reten",), "store": ("reten",), "send": ("trans", "remit"), "sending": ("trans", "remit"), "pay": ("settl", "trans"), "paid": ("settl",), "payment": ("trans", "merch"),
    "payments": ("trans", "merch"), "transfer": ("trans",), "small": ("micro",), "business": ("enter",),
    "businesses": ("enter",), "loan": ("lendi",), "loans": ("lendi",), "lend": ("lendi",), "borrow": ("lendi",),
    "village": ("rural",), "night": ("overn",), "complaint": ("griev",), "complaints": ("griev",),
    "resolve": ("redre",), "resolved": ("redre",), "resolution": ("redre",), "foreign": ("cross",),
    "abroad": ("cross",), "overseas": ("cross",), "international": ("cross",), "year": ("annua",), "yearly": ("annua",),
    "attack": ("incid",), "hack": ("incid",), "breach": ("incid",), "reported": ("repor",),
    "report": ("repor",), "tell": ("repor",), "notify": ("repor",), "charge": ("surch",), "share": ("reten",), "lender": ("origi",), "fees": ("fee",), "return": ("filin",),
    "returns": ("filin",), "file": ("filin",), "filed": ("filin",), "penalty": ("surch",), "projects": ("proje",),
}


def rule_names(texts: Iterable[str]) -> list[str]:
    """List the rule names in Patram's readings, in page order, each once."""
    return list(dict.fromkeys(match for text in texts for match in _NAME_RE.findall(text)))


def _fit(words: list[str], name: str) -> tuple[int, int] | None:
    """Score a name for these words, or None when a subject word does not fit it."""
    parts = re.findall(r"[a-z]+", subject_text(name))
    used: set[str] = set()
    hints = 0
    for word in words:
        wanted = _HINTS.get(word) or (word[:5], *_SAME_AS.get(word, ()))
        found = {part for part in parts if any(part.startswith(stem) for stem in wanted)}
        if word in _HINTS:
            hints += bool(found)
        elif not found:
            return None
        used |= found
    return (len(used) + hints, -len(parts)) if len(used) > hints or not hints else None


def subject_text(text: str) -> str:
    """Lower-case text with "in March 2022" dropped and "per day" written as "daily"."""
    return _PER_DAY_RE.sub("daily", _PERIOD_RE.sub(" ", text)).lower()


def as_rule_question(question: str, names: list[str]) -> str | None:
    """Reword an everyday question with the rule's own name, or None when no name fits it."""
    asked = _TELL_ME_RE.sub(" ", subject_text(question)).replace("how late", "grace late")
    words = [w for w in dict.fromkeys(_WORD_RE.findall(asked)) if w not in _IGNORED]
    if not any(word not in _HINTS for word in words):
        return None
    fits = [(score, -place, name) for place, name in enumerate(names) if (score := _fit(words, name)) is not None]
    if not fits:
        return None
    name = max(fits)[2]
    return f"What changed for the {name}?" if _CHANGED_RE.search(question) else f"What is the {name}?"


def closest_names(question: str, names: list[str], limit: int = 3) -> list[str]:
    """Rules that share the most subject words with the question, in page order."""
    words = [w for w in dict.fromkeys(_WORD_RE.findall(subject_text(question))) if w not in _IGNORED and w not in _HINTS]
    scored = []
    for name in names:
        parts = re.findall(r"[a-z]{3,}", name.lower())
        shared = sum(any(part.startswith((word[: max(4, len(word) - 2)], *_SAME_AS.get(word, ()))) for part in parts) for word in words)
        if shared:
            scored.append((shared, name))
    best = max((shared for shared, _ in scored), default=0)
    return [name for shared, name in scored if shared == best][:limit]


def period_end(question: str) -> date | None:
    """Read "in 2022" or "in March 2022" as the last day of that period."""
    match = _PERIOD_RE.search(question)
    if not match:
        return None
    month = _MONTHS.get((match[1] or "december").lower(), 12)
    year = int(match[2])
    return date(year, month, calendar.monthrange(year, month)[1])

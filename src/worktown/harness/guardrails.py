"""Deterministic guardrails that run before and after the model.

Kept free of I/O so they are trivial to unit test.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque

ARABIC_SCRIPT = re.compile(r"[؀-ۿݐ-ݿ]")
# Common Roman Urdu function words. Two or more hits => Roman Urdu.
ROMAN_URDU = {
    "kya", "kia", "hai", "hain", "hy", "mein", "mujhe", "mujhay", "aap", "ap", "apka",
    "apke", "kaise", "kesay", "kaisay", "kitna", "kitne", "kitni", "kab", "kahan", "kyun", "nahi",
    "nahin", "acha", "theek", "chahiye", "chahye", "karna", "karo", "krna", "kar", "ka", "ki", "ke",
    "ko", "se", "sy", "bhai", "yaar", "batao", "bataen", "bataein", "milega", "milegi", "wala", "wali",
    "abhi", "kal", "aaj", "hum", "humein", "tum", "koi", "sakta", "sakti", "sakte", "raha", "rahi",
}
GREETINGS = {
    "hi", "hello", "hey", "salam", "salaam", "assalamualaikum", "aoa", "asalam", "assalam",
    "thanks", "thank", "shukriya", "jazakallah", "ok", "okay", "good", "morning", "evening",
    "alaikum", "walaikum", "alikum", "o", "w", "you", "u", "there", "السلام", "علیکم", "شکریہ",
    # small talk: "how are you?", "are you there?", "aap kaise hain?" get the greeting, not a handoff
    "how", "are", "r", "doing", "kaise", "kaisay", "kese", "haal", "hal", "ho", "hain", "aap", "ap",
    "thx", "thankyou", "ty", "shukria",
}
THANKS = {"thanks", "thank", "thankyou", "thx", "ty", "shukriya", "shukria", "jazakallah", "شکریہ"}
_WORD = re.compile(r"[\w']+", re.UNICODE)


def detect_language(text: str) -> str:
    if ARABIC_SCRIPT.search(text):
        return "urdu"
    words = [w.lower() for w in _WORD.findall(text)]
    if sum(1 for w in words if w in ROMAN_URDU) >= 2:
        return "roman_urdu"
    return "english"


def is_greeting(text: str) -> bool:
    words = [w.lower() for w in _WORD.findall(text)]
    return 0 < len(words) <= 5 and all(w in GREETINGS for w in words)


def is_thanks(text: str) -> bool:
    """A greeting-only message that thanks ("thank you", "ok thanks"): answer "you're welcome",
    not "Hi, how can I help?"."""
    return is_greeting(text) and any(w.lower() in THANKS for w in _WORD.findall(text))


def wants_human(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return any(re.search(rf"\b{re.escape(k.lower())}\b", t) for k in keywords if k.strip())


# Asking to meet or be called is a request for a person, not a question the documents answer.
# Used only when the turn would hand off anyway: the docs still answer "how do I book an
# appointment?" when they can; otherwise the customer hears "Sure, I've passed your chat to our
# team", not "I'm not certain about that".
_MEETING = re.compile(
    r"\b(meeting|meet (you|your|someone|the team|with)|appointments?|call me|call back|callback|"
    r"schedule (a )?(call|meeting|visit)|book (a )?(call|meeting|visit|slot)|consultation|"
    r"mulaqat|mulaqaat|mulakat|milna|milne)\b|ملاقات", re.IGNORECASE)


def wants_meeting(text: str) -> bool:
    return bool(_MEETING.search(text))


def _stem(w: str) -> str:
    for suf in ("ies", "es", "s"):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[: -len(suf)] + ("y" if suf == "ies" else "")
    return w


def blocked_topic(text: str, never_answer: list[str]) -> str | None:
    """Return the matched never-answer topic, if the message is about one."""
    words = {_stem(w.lower()) for w in _WORD.findall(text)}
    for topic in never_answer:
        tw = [_stem(w.lower()) for w in _WORD.findall(topic)]
        # Single-word topics match on the word; multi-word topics need every word.
        if tw and all(w in words for w in tw):
            return topic
    return None


# A number starts at any digit that does not continue another number: not after a digit, and
# not after a digit plus "." or "," (so "1.25" never yields "25" and "2,375" never "375").
# Letters before it are fine, so a price glued to its currency is read whole: "Rs.2,375.75"
# (a reply copying a Shopify price) was read as "375.75" and a correct price handed off, and
# "Rs9,999" / "PKR12,500" / "Rs9999" (invented) must be caught, not skipped.
_NUM = re.compile(r"(?<!\d)(?<!\d[.,])(\d[\d,]*(?:\.\d+)?)")
_ANY_NUM = re.compile(r"(\d[\d,]*(?:\.\d+)?)")


def _num_key(n: str) -> str:
    """A number as compared by the grounding check: no thousands commas, no trailing decimal
    zeros. "Rs.1,916.00" on a liberty-books page and "Rs.1,916" in the reply are the same
    price; compared as text, a correct answer about Quran editions was handed off."""
    s = n.replace(",", "").rstrip(".")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def ungrounded_numbers(answer: str, context: str) -> list[str]:
    """Numbers (prices, times, quantities) in the answer that never appear in the context.

    The bot must never invent prices, fees or availability. Ignores 1-digit numbers
    (list markers, "1 day") which are too noisy to police.
    """
    # Numbers in the sources count wherever they appear, even glued to letters: a source with
    # "Plot No. E-44 & E45" grounds a reply that says "plots 44 and 45" (raffan-jiuce golden set,
    # where that reply was wrongly handed off).
    ctx_nums = {_num_key(n) for n in _ANY_NUM.findall(context)}
    bad = []
    for n in _NUM.findall(answer):
        clean = n.replace(",", "").rstrip(".")
        if len(clean.replace(".", "")) < 2:
            continue
        if _num_key(n) not in ctx_nums:
            bad.append(n)
    return bad


class RateLimiter:
    """Sliding-window limiter per key (in-process; swap for Redis when you run >1 replica)."""

    def __init__(self):
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, limit: int, window_s: float = 60.0) -> bool:
        now = time.monotonic()
        q = self._hits[key]
        while q and now - q[0] > window_s:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

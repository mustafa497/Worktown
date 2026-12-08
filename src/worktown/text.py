"""Shared text helpers: one definition of "meaningful words" for keyword search,
the CAG relevance check, and the offline FakeLLM."""
from __future__ import annotations

import re

_WORD = re.compile(r"\w+", re.UNICODE)

# Function words in English and Roman Urdu. They match every document, so they must
# never count as evidence that a question is about the company's material.
STOPWORDS = frozenset("""
the and for are but not you your yours with what when where which who whom why how can could
would should will does did has have had was were been being this that these those there here
from into about any all some much many more most our ours they them their its please tell want
need know get give just also than then very really okay thanks thank hello hey per one
kya kia hai hain hay mein main mujhe mujhay aap apka apki apke kaise kesay kaisay kab kahan kyun
kyon acha accha theek chahiye chahye karna karo kar raha rahi rahe wala wali wale bhi koi kuch
sakta sakti sakte hum tum yeh woh aur par liye kitna kitne kitni milega milegi milti milta hota
hoti hote batao bataen bataein bhai yaar
""".split())


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def content_terms(text: str) -> set[str]:
    """Lower-cased words that carry meaning: 3+ letters (or any number), not a stopword."""
    return {w for w in words(text) if (len(w) > 2 or w.isdigit()) and w not in STOPWORDS}

"""LLM adapters. AnthropicLLM is the default; FakeLLM is a deterministic stand-in
for tests and for running the pipeline without an API key."""
from __future__ import annotations

import os
import re

from pydantic import BaseModel, Field

from ..interfaces import LLMResult
from ..text import content_terms, words

PRICE_CUES = {"much", "price", "prices", "cost", "costs", "fee", "fees", "charge", "charges", "rate",
              "rates", "kitna", "kitne", "kitni", "qeemat", "timing", "timings", "time", "hours", "open"}

# USD per 1M tokens: (input, output). Cache reads bill at 5-10% of input; cache writes at 125%
# (5-minute lifetime) or 200% (1-hour lifetime).
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "fake": (0.0, 0.0),  # offline stand-in: free, never consumes the daily budget
}


CACHE_WRITE_MULT = {"5m": 1.25, "1h": 2.0}
# Cache reads as a share of the input price: 10% on most models, 5% on the 5.5 Sonnet and Opus
# ($0.10 and $0.20 per 1M tokens).
CACHE_READ_MULT = {"claude-sonnet-5-5": 0.05, "claude-opus-5-5": 0.05}


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0,
             cache_write: int = 0, ttl: str = "5m") -> float:
    """input_tokens is the uncached part only (the API reports cache reads and writes apart)."""
    pin, pout = PRICES.get(model, (2.0, 10.0))
    return (input_tokens * pin + cache_read * pin * CACHE_READ_MULT.get(model, 0.1)
            + cache_write * pin * CACHE_WRITE_MULT.get(ttl, 1.25)
            + output_tokens * pout) / 1_000_000


class GroundedAnswer(BaseModel):
    answerable: bool = Field(description="False when the sources do not contain the answer or the topic is off-limits")
    answer: str = Field(description="The reply to send the customer. Empty if not answerable.")
    used_sources: list[int] = Field(description="Source numbers [n] relied on")
    confidence: float = Field(description="0 to 1: how fully the sources support the answer")
    open_documents: list[str] = Field(
        default_factory=list,
        description="Ids from <library> (e.g. \"d4\") whose full text is needed to answer; empty otherwise")


class AnthropicLLM:
    def __init__(self):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=2, timeout=30.0)

    def answer(self, *, model: str, system: str, context: str, history: list[dict], question: str,
               language: str, cache_ttl: str = "5m") -> LLMResult:
        messages = [*history, {"role": "user", "content": context}]
        cache = {"type": "ephemeral"} if cache_ttl == "5m" else {"type": "ephemeral", "ttl": cache_ttl}
        kwargs = dict(
            model=model,
            max_tokens=2048,
            # One breakpoint at the end of the system prompt (shelves 0-2): everything after it
            # (history, sources, the question) changes per turn and is never worth caching.
            system=[{"type": "text", "text": system, "cache_control": cache}],
            messages=messages,
            output_format=GroundedAnswer,
        )
        # Support chat is latency-sensitive: keep reasoning effort low.
        resp = self.client.messages.parse(**kwargs, output_config={"effort": "low"})
        u = resp.usage
        base = LLMResult(answer="", answerable=False, confidence=0.0, model=resp.model,
                         input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
                         cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                         cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0)
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            base.refused = resp.stop_reason == "refusal"
            return base
        p: GroundedAnswer = resp.parsed_output
        base.answer = p.answer.strip()
        base.answerable = p.answerable and bool(base.answer)
        base.confidence = max(0.0, min(1.0, p.confidence))
        base.used_sources = [i for i in p.used_sources if isinstance(i, int)]
        base.open_documents = [str(i) for i in (p.open_documents or [])][:4]
        return base


class FakeLLM:
    """Extractive stand-in: answers with the best-matching sentence from source 1.

    Lets the whole pipeline (and evals for retrieval/refusal) run offline.
    """

    def answer(self, *, model: str, system: str, context: str, history: list[dict], question: str,
               language: str, **_) -> LLMResult:
        qwords = content_terms(question)
        # Price/time questions should prefer sentences that state a number.
        wants_number = bool(PRICE_CUES & set(words(question)))
        # Candidate passages: RAG source 1 and every CAG cached document.
        pools: list[tuple[int, str]] = []
        m = re.search(r'<source n="1"[^>]*>\n(.*?)\n</source>', context, re.S)
        if m:
            pools.append((1, m.group(1).split("\n", 1)[-1]))
        for body in re.findall(r"<cached_document[^>]*>\n(.*?)\n</cached_document>", system, re.S):
            pools.append((0, body))
        for n, body in re.findall(r'<source n="(\d+)"[^>]*opened="true">\n(.*?)\n</source>', context, re.S):
            pools.append((int(n), body))
        best, best_src, overlap, best_score = "", 1, 0, 0.0
        for src, body in pools:
            for s in re.split(r"(?<=[.!?])\s+|\n+", body):
                s = s.strip()
                if len(s) <= 10 or s.startswith("#"):
                    continue
                ov = len(qwords & content_terms(s))
                score = ov + (0.5 if wants_number and re.search(r"\d", s) else 0.0)
                if ov and score > best_score:
                    best, best_src, overlap, best_score = s, src, ov, score
        if overlap < 2 and 'opened="true"' not in context:
            # Like the real model: nothing in front of it answers well, but a <library> line
            # names a document that covers the question -> ask to open it.
            lib = re.search(r"<library>\n(.*?)\n</library>", system, re.S)
            lines = re.findall(r"^\[(d\d+)\] (.*)$", lib.group(1), re.M) if lib else []
            scored = sorted(((len(qwords & content_terms(text)), i) for i, text in lines), reverse=True)
            if scored and scored[0][0] >= 2 and scored[0][0] > overlap:
                return LLMResult(answer="", answerable=False, confidence=0.0, model="fake",
                                 open_documents=[scored[0][1]], input_tokens=len(context) // 4)
        return LLMResult(answer=best, answerable=overlap > 0, confidence=min(1.0, 0.3 + 0.2 * overlap),
                         used_sources=[best_src], model="fake", input_tokens=len(context) // 4,
                         output_tokens=len(best) // 4)


def get_llm():
    if os.environ.get("WORKTOWN_LLM") == "fake":
        return FakeLLM()
    return AnthropicLLM()

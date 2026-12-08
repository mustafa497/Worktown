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

# USD per 1M tokens: (input, output). Cache reads bill at 10% of input.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
    "fake": (0.0, 0.0),  # offline stand-in: free, never consumes the daily budget
}


def cost_usd(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0) -> float:
    pin, pout = PRICES.get(model, (2.0, 10.0))
    return (input_tokens * pin + cache_read * pin * 0.1 + output_tokens * pout) / 1_000_000


class GroundedAnswer(BaseModel):
    answerable: bool = Field(description="False when the sources do not contain the answer or the topic is off-limits")
    answer: str = Field(description="The reply to send the customer. Empty if not answerable.")
    used_sources: list[int] = Field(description="Source numbers [n] relied on")
    confidence: float = Field(description="0 to 1: how fully the sources support the answer")


class AnthropicLLM:
    def __init__(self):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=2, timeout=30.0)

    def answer(self, *, model: str, system: str, context: str, history: list[dict], question: str,
               language: str) -> LLMResult:
        messages = [*history, {"role": "user", "content": context}]
        kwargs = dict(
            model=model,
            max_tokens=2048,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,
            output_format=GroundedAnswer,
        )
        # Support chat is latency-sensitive: keep reasoning effort low.
        resp = self.client.messages.parse(**kwargs, output_config={"effort": "low"})
        u = resp.usage
        base = LLMResult(answer="", answerable=False, confidence=0.0, model=resp.model,
                         input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
                         cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0)
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            base.refused = resp.stop_reason == "refusal"
            return base
        p: GroundedAnswer = resp.parsed_output
        base.answer = p.answer.strip()
        base.answerable = p.answerable and bool(base.answer)
        base.confidence = max(0.0, min(1.0, p.confidence))
        base.used_sources = [i for i in p.used_sources if isinstance(i, int)]
        return base


class FakeLLM:
    """Extractive stand-in: answers with the best-matching sentence from source 1.

    Lets the whole pipeline (and evals for retrieval/refusal) run offline.
    """

    def answer(self, *, model: str, system: str, context: str, history: list[dict], question: str,
               language: str) -> LLMResult:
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
        return LLMResult(answer=best, answerable=overlap > 0, confidence=min(1.0, 0.3 + 0.2 * overlap),
                         used_sources=[best_src], model="fake", input_tokens=len(context) // 4,
                         output_tokens=len(best) // 4)


def get_llm():
    if os.environ.get("WORKTOWN_LLM") == "fake":
        return FakeLLM()
    return AnthropicLLM()

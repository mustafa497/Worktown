"""Deciders: typed decisions (a label, a score, a probability) from a fast model beside Claude.

Claude writes every reply. A Decider answers the yes/no questions the pipeline asks with rules
today (is this passage relevant, which catalog document covers the question, does the customer
want a person). Nothing calls one yet: the plan is shadow mode first (log its answers next to the
rules' on evals and traces), then switch one decision per client where it measurably wins.

TypeSafeDecider wraps `typesafe-sdk` (TypeSafe AI's Jev), an optional extra:
    uv sync --extra jev        # and TYPESAFE_API_KEY=... in .env
FakeDecider answers from word overlap, offline, for tests (or WORKTOWN_DECIDER=fake).
"""
from __future__ import annotations

import os
from functools import lru_cache

from ..config import ClientConfig
from ..interfaces import Ask, Decider, Decision, DecisionResult
from ..text import content_terms

# Input only, no output charge. Third-party figure (gradually.ai, Sept 2026), not yet on
# TypeSafe's own price page: check the invoice before trusting cost reports built on it.
JEV_USD_PER_MTOK_IN = 0.042

# Ask.kind -> the SDK's answer type.
_SDK_TYPE = {"choice": "choice", "score": "score", "truth": "noul"}


class DecisionError(RuntimeError):
    """The decider could not answer (not installed, no key, timeout, API error, odd reply).
    Callers keep the rule-based decision: a decider must never block a customer reply."""


def decision_cost_usd(result: DecisionResult) -> float:
    return result.input_tokens * JEV_USD_PER_MTOK_IN / 1_000_000


class TypeSafeDecider:
    def __init__(self, *, model: str = "jev-latest", api_key: str | None = None,
                 timeout_s: float = 3.0, client=None):
        """`client`: an already built TypeSafeClient (tests pass a stub); else one is built here."""
        try:
            import typesafe_sdk
        except ImportError as e:
            raise DecisionError("decider.provider is 'typesafe' but typesafe-sdk is not installed: "
                                "run `uv sync --extra jev`") from e
        self._sdk = typesafe_sdk
        self.model = model
        if client is None:
            try:
                # One retry at most, and the whole call (retries included) within timeout_s.
                client = typesafe_sdk.TypeSafeClient(
                    api_key=api_key, model=model, timeout=timeout_s,
                    retry=typesafe_sdk.RetryPolicy(max_retries=1, timeout=timeout_s))
            except typesafe_sdk.TypeSafeError as e:  # e.g. no key
                raise DecisionError(f"{type(e).__name__}: {e}") from e
        self.client = client

    def _question(self, ask: Ask):
        t = self._sdk
        if ask.kind == "choice":
            return t.Choice(instructions=ask.instructions, criteria=dict(ask.criteria or {}))
        if ask.kind == "score":
            return t.Score(instructions=ask.instructions, criteria=list(ask.criteria or ()))
        if ask.kind == "truth":
            return t.Noul(instructions=ask.instructions, criteria=ask.criteria)
        raise ValueError(f"unknown question kind {ask.kind!r}")

    def decide(self, *, state: dict[str, str], questions: dict[str, Ask]) -> DecisionResult:
        if not questions:
            return DecisionResult(decisions={}, model=self.model)
        try:
            resp = self.client.system_one(
                state=dict(state), questions={k: self._question(a) for k, a in questions.items()})
        except self._sdk.TypeSafeError as e:  # API, auth, rate limit, timeout, malformed reply
            raise DecisionError(f"{type(e).__name__}: {e}") from e

        out: dict[str, Decision] = {}
        for name, ask in questions.items():
            a = resp.answers.get(name)
            if a is None or a.type != _SDK_TYPE[ask.kind]:
                raise DecisionError(f"no {ask.kind} answer for {name!r}")
            if ask.kind == "choice":
                out[name] = Decision("choice", a.choice, dict(a.probabilities), a.confidence)
            elif ask.kind == "score":
                out[name] = Decision("score", a.score, dict(a.probabilities), a.confidence)
            else:
                out[name] = Decision("truth", a.noul)
        u = resp.usage
        return DecisionResult(decisions=out, model=resp.model or self.model,
                              input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0)

    def close(self) -> None:
        self.client.close()


class FakeDecider:
    """Offline stand-in: answers from shared words between the question and the state.
    Deterministic and crude; it exists so the plumbing runs in tests without a key."""

    def decide(self, *, state: dict[str, str], questions: dict[str, Ask]) -> DecisionResult:
        known = content_terms(" ".join(state.values()))
        out: dict[str, Decision] = {}
        for name, ask in questions.items():
            if ask.kind == "choice":
                labels = dict(ask.criteria or {})
                hits = {lab: len(content_terms(f"{lab} {desc or ''}") & known) for lab, desc in labels.items()}
                total = sum(hits.values())
                probs = ({lab: n / total for lab, n in hits.items()} if total
                         else {lab: 1 / len(labels) for lab in labels})
                best = max(labels, key=lambda lab: hits[lab])  # ties: the first label
                out[name] = Decision("choice", best, probs, probs[best])
            else:
                terms = content_terms(ask.instructions) - {k.lower() for k in state}  # the `names` are not content
                share = len(terms & known) / len(terms) if terms else 0.0
                if ask.kind == "score":
                    top = len(ask.criteria or ()) - 1
                    out[name] = Decision("score", round(share * top, 2), {}, share)
                else:
                    out[name] = Decision("truth", round(share, 3))
        return DecisionResult(decisions=out, model="fake")


@lru_cache(maxsize=8)
def _typesafe(model: str, api_key: str, timeout_s: float) -> TypeSafeDecider:
    # One client per settings: it keeps its HTTP connection open between turns.
    return TypeSafeDecider(model=model, api_key=api_key, timeout_s=timeout_s)


def get_decider(cfg: ClientConfig) -> Decider | None:
    """The client's decider, or None when `decider.provider` is "off" (the default).
    WORKTOWN_DECIDER=fake swaps in FakeDecider for an enabled client, like WORKTOWN_LLM=fake."""
    d = cfg.decider
    if d.provider == "off":
        return None
    if os.environ.get("WORKTOWN_DECIDER") == "fake":
        return FakeDecider()
    key = os.environ.get(d.api_key_env, "").strip()
    if not key:
        raise DecisionError(f"decider.provider is '{d.provider}' but {d.api_key_env} is not set")
    return _typesafe(d.model, key, d.timeout_s)

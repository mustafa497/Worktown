"""Small protocols. Default implementations live next to them; others slot in
without touching callers (e.g. PgVectorStore, OpenAIEmbedder, MetaWhatsAppChannel).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np


@dataclass
class Document:
    source: str  # relative path or URL
    title: str
    text: str
    kind: str  # pdf, docx, md, txt, html, csv, web
    warnings: list[str] = field(default_factory=list)  # e.g. layout PDF parser fell back to plain


@dataclass
class Chunk:
    tenant_id: str
    source: str
    title: str
    heading: str
    text: str
    ordinal: int
    content_hash: str
    id: int | None = None
    doc_type: str = "text"  # faq | table | list | text: how it was chunked (chunker.doc_type)


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused score
    vector_score: float = 0.0  # cosine similarity, used for the confidence floor
    keyword_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None  # cross-encoder relevance 0..1 (None: reranker off)


@dataclass
class LLMResult:
    answer: str
    answerable: bool
    confidence: float
    used_sources: list[int] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0  # written to the prompt cache this call (billed above input price)
    refused: bool = False
    # Catalog ids ("d4") the model wants opened to answer (progressive disclosure, shelf 4).
    open_documents: list[str] = field(default_factory=list)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...  # (n, dim) float32, L2-normalised


class VectorStore(Protocol):
    def upsert(self, tenant_id: str, chunks: list[Chunk], vectors: np.ndarray) -> int: ...
    def delete_source(self, tenant_id: str, source: str) -> None: ...
    def keyword_search(self, tenant_id: str, query: str, k: int) -> list[tuple[Chunk, float]]: ...
    def vector_search(self, tenant_id: str, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...
    def stats(self, tenant_id: str) -> dict: ...


class LLM(Protocol):
    def answer(self, *, model: str, system: str, context: str, history: list[dict], question: str,
               language: str) -> LLMResult: ...


@dataclass(frozen=True)
class Ask:
    """One typed question for a Decider. Build with Ask.choice / Ask.score / Ask.truth.

    choice: criteria maps each label to a description (None = label speaks for itself).
    score:  criteria lists levels from lowest to highest; the answer is a 0-based level number
            (a probability-weighted average, so it can fall between levels).
    truth:  the probability that `instructions` is true (0..1); criteria, if given, maps
            "true"/"false" to what each means."""
    kind: Literal["choice", "score", "truth"]
    instructions: str
    criteria: dict[str, str | None] | tuple[str, ...] | None = None

    @staticmethod
    def choice(instructions: str, criteria: dict[str, str | None]) -> Ask:
        if not criteria:
            raise ValueError("a choice needs at least one label")
        return Ask("choice", instructions, dict(criteria))

    @staticmethod
    def score(instructions: str, levels: Sequence[str]) -> Ask:
        if not levels:
            raise ValueError("a score needs at least one level")
        return Ask("score", instructions, tuple(levels))

    @staticmethod
    def truth(instructions: str, true: str | None = None, false: str | None = None) -> Ask:
        crit = {"true": true, "false": false} if (true or false) else None
        return Ask("truth", instructions, crit)


@dataclass
class Decision:
    kind: str  # "choice" | "score" | "truth"
    value: str | float  # chosen label; score level (0..n-1); probability the statement is true
    probabilities: dict = field(default_factory=dict)  # label -> p (choice) or level -> p (score)
    confidence: float | None = None  # choice and score only


@dataclass
class DecisionResult:
    decisions: dict[str, Decision]  # keyed like the questions
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class Decider(Protocol):
    """Typed decisions (no prose) from a fast decision model, e.g. TypeSafe Jev.

    `state` is named text the questions refer to in backticks ("Does `passages` answer
    `question`?"). Claude still writes every reply; a Decider only answers questions."""
    def decide(self, *, state: dict[str, str], questions: dict[str, Ask]) -> DecisionResult: ...


class Channel(Protocol):
    name: str

    def send(self, to: str, text: str) -> None: ...

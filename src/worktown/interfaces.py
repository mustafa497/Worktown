"""Small protocols. Default implementations live next to them; others slot in
without touching callers (e.g. PgVectorStore, OpenAIEmbedder, MetaWhatsAppChannel).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np


@dataclass
class Document:
    source: str  # relative path or URL
    title: str
    text: str
    kind: str  # pdf, docx, md, txt, html, csv, web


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
    refused: bool = False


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


class Channel(Protocol):
    name: str

    def send(self, to: str, text: str) -> None: ...

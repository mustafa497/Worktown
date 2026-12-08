"""Hybrid retrieval: FTS5 keyword + vector, fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import re

from .config import ClientConfig
from .embed import get_embedder
from .interfaces import Hit
from .store import SqliteStore, get_store

RRF_K = 60
_AUTO = object()

# A customer writing to a business says "you" and means the business. The reranker learned
# from web searches, which name what they ask about: on the karpov-chess-club site "where are
# you located?" scored the contact page 0.0001, and the same question with the company's name
# added 0.93. Such questions are searched with the name appended; the question itself is kept
# (replacing "you" would break titles such as "Me Before You").
_ADDRESSES_US = re.compile(
    r"\b(you|your|yours|yourself|yourselves|u|ur|aap|ap|aapka|apka|aapki|apki|aapke|apke|aapko|apko"
    r"|tum|tumhara|tumhari|tumhare|tumhe|tumhein)\b|آپ", re.I)
# "what is this?" as a whole message asks what the business is.
_WHAT_IS_THIS = re.compile(
    r"^\W*(what|who)\s*(is|'s|s)?\s+(this|that|it)"
    r"(\s+(about|for|place|business|company|page|number|service|account|bot|chat|website|site))?\W*$"
    r"|^\W*(ye|yeh|yah)\s+(kya|kia|kiya)\s+(hai|he|h)\W*$|^\W*یہ\s+کیا\s+ہے\W*$", re.I)


def business_query(query: str, company: str) -> str | None:
    """The query to search for a question about the business itself, or None for any other
    question. "where are you located?" -> "where are you located? (Acme)"; "what is this?" ->
    "what is Acme?". Every chunk carries the company's name, so these queries score higher
    across the board: the harness holds them to a higher confidence bar (RERANK_ABOUT_US)."""
    company = company.strip()
    if not company:
        return None
    if _WHAT_IS_THIS.match(query.strip()):
        return f"what is {company}?"
    if _ADDRESSES_US.search(query):
        return f"{query} ({company})"
    return None


RERANK_CANDIDATES = 12  # hybrid search gathers these; the reranker orders them; top_k are kept


def retrieve(cfg: ClientConfig, query: str, store: SqliteStore | None = None, embedder=None,
             top_k: int | None = None, reranker=_AUTO, named_query: str | None = None) -> list[Hit]:
    """Hybrid search (keyword + vector, RRF), then cross-encoder reranking when available.

    named_query: the question with the company named (business_query). Its candidates are
    interleaved with the plain question's, and the reranker scores against it. Searching with
    the name alone favours chunks that contain it: a coach list from the site's API, or an
    uploaded "price-list.pdf", carry no company name and never made the candidate list."""
    k = top_k or cfg.retrieval.top_k
    if reranker is _AUTO:
        from .rerank import get_reranker

        reranker = get_reranker()
    n = max(k, RERANK_CANDIDATES) if reranker else k
    hits = _hybrid(cfg, query, store, embedder, n)
    if named_query:
        hits = _interleave(_hybrid(cfg, named_query, store, embedder, n), hits, n)
    if reranker and hits:
        for h, s in zip(hits, reranker.scores(named_query or query, [h.chunk.text for h in hits])):
            h.rerank_score = s
        hits.sort(key=lambda h: h.rerank_score, reverse=True)
    return hits[:k]


def _interleave(a: list[Hit], b: list[Hit], n: int) -> list[Hit]:
    """a1, b1, a2, b2, ... without repeats, up to n: the best of both searches."""
    out: list[Hit] = []
    seen: set[str] = set()
    for i in range(max(len(a), len(b))):
        for h in (a[i] if i < len(a) else None, b[i] if i < len(b) else None):
            if h is not None and h.chunk.content_hash not in seen and len(out) < n:
                seen.add(h.chunk.content_hash)
                out.append(h)
    return out


def _body(h: Hit) -> str:
    """A chunk's text without its heading-path line, normalised: equal for a block repeated on
    every page of a site ("Ready to start your journey? Join hundreds of students...")."""
    text = h.chunk.text.split("\n", 1)[1] if "\n" in h.chunk.text else h.chunk.text
    return " ".join(text.lower().split())


def _hybrid(cfg: ClientConfig, query: str, store: SqliteStore | None, embedder, k: int) -> list[Hit]:
    store = store or get_store()
    embedder = embedder or get_embedder()
    pool = max(cfg.retrieval.top_k * 4, 20)  # per-method pool; not grown by reranker candidates
    tenant = cfg.client_id

    vec = embedder.embed([query])[0]
    vhits = store.vector_search(tenant, vec, pool)
    khits = store.keyword_search(tenant, query, pool)

    fused: dict[str, Hit] = {}
    for rank, (c, sim) in enumerate(vhits):
        h = fused.setdefault(c.content_hash, Hit(chunk=c, score=0.0))
        h.score += cfg.retrieval.vector_weight / (RRF_K + rank + 1)
        h.vector_score, h.vector_rank = sim, rank
    for rank, (c, _) in enumerate(khits):
        h = fused.setdefault(c.content_hash, Hit(chunk=c, score=0.0))
        h.score += cfg.retrieval.keyword_weight / (RRF_K + rank + 1)
        h.keyword_rank = rank
    # Keyword-only hits still need a similarity for the confidence floor: use their stored
    # vectors (re-embedding chunk text at question time was the slowest step of a search).
    missing = [h for h in fused.values() if h.vector_rank is None]
    if missing:
        known = store.similarities(tenant, [h.chunk.id for h in missing if h.chunk.id is not None], vec) \
            if hasattr(store, "similarities") else {}
        rest = [h for h in missing if h.chunk.id not in known]
        for h in missing:
            if h.chunk.id in known:
                h.vector_score = known[h.chunk.id]
        if rest:
            import numpy as np

            for h, v in zip(rest, embedder.embed([h.chunk.text for h in rest])):
                h.vector_score = float(np.dot(v, vec))
    # A block repeated on every page (a sign-up banner) took 5 of 12 candidate slots on the
    # karpov-chess-club site: keep its best-ranked copy only.
    out: list[Hit] = []
    bodies: set[str] = set()
    for h in sorted(fused.values(), key=lambda h: h.score, reverse=True):
        b = _body(h)
        if b in bodies:
            continue
        bodies.add(b)
        out.append(h)
        if len(out) == k:
            break
    return out

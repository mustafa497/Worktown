"""CAG + RAG.

CAG (cache-augmented generation): the few documents customers ask about most
(FAQ, pricing) are loaded whole into the system prompt, which is prompt-cached,
so they are always in context and cost ~10% of normal input tokens on repeat turns.

RAG searches everything else. Pinned docs stay indexed so the confidence floor
still sees them, but their chunks are not repeated in <sources>.

Pick what to pin from traces: suggest_pins() ranks sources by how often answers use them.
"""
from __future__ import annotations

import fnmatch
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import ClientConfig
from .ingest.loaders import SUPPORTED, UnreadableDocument, load_path
from .store import SqliteStore
from .text import content_terms

CHARS_PER_TOKEN = 4  # rough; good enough for a budget cap


@dataclass
class CachedKnowledge:
    text: str = ""
    sources: list[str] = field(default_factory=list)
    tokens: int = 0
    dropped: list[str] = field(default_factory=list)  # pinned but over the token cap
    warnings: list[str] = field(default_factory=list)
    terms: frozenset[str] = frozenset()  # meaningful words in the cached text (relevance check)

    def __bool__(self) -> bool:
        return bool(self.text)


# Fallback pins, in priority order, used only when the configured patterns match no document:
# who the company is, how to reach it, what it offers (a customer's first questions), its
# policies, then the home page (its own summary; first to go when over the cap). "*services*"
# and "*fees*" on purpose: "*service*" would pin long terms-of-service pages, "*fee*" feedback.
AUTO_PIN = ["*about*", "*faq*", "*contact*", "*services*", "*program*", "*course*", "*admission*",
            "*pricing*", "*fees*", "*plans*", "*store*", "*branch*", "*location*", "*timing*",
            "*hours*", "*shipping*", "*deliver*", "*return*", "*refund*", "home-*"]


def _matches(rel: str, source: str, patterns: list[str]) -> int | None:
    """Index of the first matching pattern (pin order = priority), else None."""
    name = Path(rel).name.lower()
    for i, p in enumerate(patterns):
        p = p.lower()
        if fnmatch.fnmatch(rel.lower(), p) or fnmatch.fnmatch(name, p) or fnmatch.fnmatch(source.lower(), p):
            return i
    return None


_cache: dict[tuple, CachedKnowledge] = {}


def load_cached_knowledge(cfg: ClientConfig) -> CachedKnowledge:
    if not cfg.cag.enabled or not cfg.cag.pinned or not cfg.docs_dir.exists():
        return CachedKnowledge()
    files = sorted(p for p in cfg.docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    key = (cfg.client_id, tuple(cfg.cag.pinned), cfg.cag.max_tokens,
           tuple((str(p), p.stat().st_mtime_ns) for p in files))
    if key in _cache:
        return _cache[key]

    candidates = []
    loaded: list = []
    for p in files:
        rel = p.relative_to(cfg.docs_dir).as_posix()
        try:
            doc = load_path(p, cfg.docs_dir, cfg.ingest.pdf_parser)
        except UnreadableDocument:
            continue
        rank = _matches(rel, doc.source, cfg.cag.pinned)
        if rank is not None:
            candidates.append((rank, rel, doc))
        loaded.append((rel, doc))
    auto = False
    if not candidates:
        # The configured patterns match nothing (the default "faq*" never matches scraped
        # "pages-..." files): pin the pages customers ask about most, so "what is <company>",
        # contact and policy questions always have their page in context.
        for rel, doc in loaded:
            rank = _matches(rel, doc.source, AUTO_PIN)
            if rank is not None:
                candidates.append((rank, rel, doc))
        auto = bool(candidates)
    candidates.sort(key=lambda t: (t[0], t[1]))

    ck = CachedKnowledge()
    parts: list[str] = []
    budget = cfg.cag.max_tokens * CHARS_PER_TOKEN
    used = 0
    for _, _, doc in candidates:
        block = f'<cached_document from="{doc.source}">\n{doc.text}\n</cached_document>'
        if used + len(block) > budget:
            ck.dropped.append(doc.source)
            continue
        parts.append(block)
        used += len(block)
        ck.sources.append(doc.source)
    ck.text = "\n".join(parts)
    ck.tokens = len(ck.text) // CHARS_PER_TOKEN
    ck.terms = frozenset(content_terms(ck.text))
    if ck.dropped:
        ck.warnings.append(f"CAG cap of {cfg.cag.max_tokens} tokens reached; not cached (still searched "
                           f"by RAG): {', '.join(ck.dropped)}")
    if auto:
        ck.warnings.append(f"CAG: no documents match pinned patterns {cfg.cag.pinned}; "
                           f"auto-pinned key pages: {', '.join(ck.sources)}")
    elif not candidates:
        ck.warnings.append(f"CAG: no documents match pinned patterns {cfg.cag.pinned}")
    _cache[key] = ck
    if len(_cache) > 64:
        _cache.pop(next(iter(_cache)))
    return ck


def suggest_pins(store: SqliteStore, tenant_id: str, top: int = 3, limit: int = 500) -> list[dict]:
    """Rank sources by how often answered turns relied on them ("what people ask about most")."""
    counts: Counter[str] = Counter()
    for t in store.traces(tenant_id, limit=limit):
        if t["outcome"] != "answered":
            continue
        used = {c["source"] for c in t["chunks"] if c.get("used")}
        counts.update(used or {c["source"] for c in t["chunks"][:1]})
    total = sum(counts.values()) or 1
    return [{"source": s, "answers": n, "share": round(n / total, 3)} for s, n in counts.most_common(top)]

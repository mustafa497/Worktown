"""Progressive disclosure: what the model sees always, what it sees per question, what it can ask for.

Four shelves (full write-up: docs/PROGRESSIVE-DISCLOSURE.md):

  shelf 0  rules + identity         system prompt, cached         always        (prompts.py)
  shelf 1  core documents, whole    system prompt, cached         always        (this module)
  shelf 2  library catalog          system prompt, cached         always        (this module)
  shelf 3  search hits (RAG)        user turn                     per question  (retrieval.py)
  shelf 4  opened documents         user turn, 2nd model call     on request    (open_documents)

Two modes pick what goes on shelf 1:
- full    (small businesses): the whole corpus fits under cag.full_max_tokens, so every document
          is on shelf 1. The model reads everything; the prompt cache bills it at 10% after the
          first write. Search still runs: it drives the confidence gate, and its top hits are
          repeated next to the question so the model looks at the right place (long-context
          models find facts at the start and end of a prompt more reliably than in the middle).
- tiered  (large businesses): only the pinned documents (FAQ, about, contact, policies) are on
          shelf 1, capped at cag.max_tokens. Every other document is one line in the catalog
          (shelf 2): id, title, headings. RAG brings the passages that match the question
          (shelf 3). When those passages are not enough but the catalog names a document that
          has the answer, the model asks for it and gets one more call with it (shelf 4).
          The model never wades through 100k tokens, and it still knows what exists.

Pinned docs stay indexed, so the confidence gate still sees them, but their chunks are not
repeated in <sources> (except as full-mode focus passages).

Pick what to pin from traces: suggest_pins() ranks sources by how often answers use them.
"""
from __future__ import annotations

import fnmatch
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .config import ClientConfig
from .ingest.loaders import SUPPORTED, UnreadableDocument, load_path, parse_cache_stamp
from .review import load_overrides, overrides_path, reviewed_text
from .store import SqliteStore
from .text import content_terms

CHARS_PER_TOKEN = 4  # rough; good enough for a budget cap
MAX_OPEN_DOCS = 2  # documents opened per turn: each one is more text for the model to search
MAX_HEADINGS = 6  # per catalog line


@dataclass
class LibraryDoc:
    """A document listed in the catalog (shelf 2), which the model can ask to open (shelf 4)."""
    id: str  # "d1", "d2"...: numbered by path, so stable between turns (prompt cache)
    source: str
    title: str
    text: str
    headings: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return len(self.text) // CHARS_PER_TOKEN


@dataclass
class CachedKnowledge:
    text: str = ""  # shelf 1: core documents, whole
    sources: list[str] = field(default_factory=list)
    tokens: int = 0
    dropped: list[str] = field(default_factory=list)  # wanted on shelf 1 but over the token cap
    warnings: list[str] = field(default_factory=list)
    # Meaningful words the model can see in the system prompt (core text + catalog lines): the
    # confidence gate lets the model try a question that shares them.
    terms: frozenset[str] = frozenset()
    mode: str = "off"  # "full" | "tiered" | "off" (cag disabled: pure RAG)
    catalog: str = ""  # shelf 2: one line per document not on shelf 1
    catalog_terms: frozenset[str] = frozenset()  # meaningful words in the catalog lines
    library: dict[str, LibraryDoc] = field(default_factory=dict)  # catalog id -> document
    corpus_tokens: int = 0  # all readable documents together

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


def _headings(text: str, title: str) -> list[str]:
    """Markdown headings in order, without repeats or the title itself: what the document covers."""
    seen = {title.strip().lower()}
    head = title.strip().lower()[:25]  # product pages repeat their title as headings
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("#"):
            continue
        h = " ".join(s.lstrip("#").split())[:60]
        if h and h.lower() not in seen and not (len(head) >= 8 and h.lower().startswith(head)):
            seen.add(h.lower())
            out.append(h)
    return out


_TITLE_SEP = re.compile(r"\s+[|\-–—�:]\s+")


def _strip_boilerplate(docs: list[LibraryDoc]) -> None:
    """Scraped pages repeat site chrome: on liberty-books every collection page had the headings
    "Book Categories; Sort by:; Recently Viewed Products" and a title ending "- Liberty Books".
    In the catalog that is noise that costs tokens. Headings found in a fifth of the documents
    (and at least 3; liberty's chrome was on 11 of 35), and a title suffix shared by half of
    them, are left out."""
    if len(docs) < 3:
        return
    seen = Counter(h.lower() for d in docs for h in set(d.headings))
    common = {h for h, n in seen.items() if n >= max(3, len(docs) / 5)}
    for d in docs:
        d.headings = [h for h in d.headings if h.lower() not in common]
    tails = Counter(_TITLE_SEP.split(d.title)[-1].strip().lower() for d in docs if _TITLE_SEP.search(d.title))
    tail, n = tails.most_common(1)[0] if tails else ("", 0)
    if tail and n >= len(docs) / 2:
        for d in docs:
            parts = _TITLE_SEP.split(d.title)
            if len(parts) > 1 and parts[-1].strip().lower() == tail:
                d.title = d.title[: d.title.lower().rfind(tail)].rstrip(" |-:–—�") or d.title


def _catalog(docs: list[LibraryDoc], max_tokens: int) -> tuple[str, list[LibraryDoc]]:
    """Shelf 2 text and the documents it lists. Over the cap, headings are shortened first,
    then dropped, then the last documents are left out (search still finds them)."""
    budget = max_tokens * CHARS_PER_TOKEN

    def line(d: LibraryDoc, n_headings: int) -> str:
        hs = "; ".join(d.headings[:n_headings])
        return f"[{d.id}] {d.title} ({d.source}, ~{d.tokens} tokens)" + (f": {hs}" if hs else "")

    for n in (MAX_HEADINGS, 3, 0):
        lines = [line(d, n) for d in docs]
        if sum(len(s) + 1 for s in lines) <= budget:
            return "\n".join(lines), list(docs)
    listed: list[LibraryDoc] = []
    lines, used = [], 0
    for d in docs:
        s = line(d, 0)
        if used + len(s) + 1 > budget - 80:
            break
        lines.append(s)
        listed.append(d)
        used += len(s) + 1
    lines.append(f"(+{len(docs) - len(listed)} more documents, reachable through search only)")
    return "\n".join(lines), listed


_cache: dict[tuple, CachedKnowledge] = {}


def _review_key(cfg: ClientConfig) -> tuple:
    """Changes when a reviewer's override may change a document's text: the file itself, or a
    setting that moves chunk boundaries (overrides match by chunk hash)."""
    try:
        s = overrides_path(cfg).stat()
    except OSError:
        return ()
    return (s.st_mtime_ns, s.st_size, cfg.retrieval.chunk_size, cfg.retrieval.chunk_overlap,
            cfg.identity.company_name, tuple(cfg.doc_types.items()))


def load_cached_knowledge(cfg: ClientConfig) -> CachedKnowledge:
    """Shelves 1 and 2 for a client: byte-identical between turns until a document changes."""
    if not cfg.cag.enabled or not cfg.docs_dir.exists():
        return CachedKnowledge()
    files = sorted(p for p in cfg.docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    # parse_cache_stamp: a Build that lays out a PDF makes the next turn reload its text.
    key = (cfg.client_id, cfg.cag.model_dump_json(), cfg.pdf_parser, parse_cache_stamp(),
           _review_key(cfg), tuple((str(p), p.stat().st_mtime_ns) for p in files))
    if key in _cache:
        return _cache[key]

    overrides = load_overrides(cfg)
    loaded: list[tuple[str, object]] = []
    for p in files:
        rel = p.relative_to(cfg.docs_dir).as_posix()
        try:
            # Runs on customer turns: never the layout model here (seconds per page, ~1 GB).
            # A PDF uploaded but not yet built is read as plain text until the next Build.
            doc = load_path(p, cfg.docs_dir, pdf_parser=cfg.pdf_parser, parse_pdf=False)
        except UnreadableDocument:
            continue
        # A chunk a reviewer excluded or corrected must not reach the model through the cached
        # prompt, the catalog or an opened document either.
        doc.text = reviewed_text(cfg, doc, overrides)
        if doc.text.strip():
            loaded.append((rel, doc))

    ck = CachedKnowledge()
    ck.corpus_tokens = sum(len(d.text) for _, d in loaded) // CHARS_PER_TOKEN
    mode = cfg.cag.mode
    if mode == "auto":
        mode = "full" if ck.corpus_tokens <= cfg.cag.full_max_tokens else "tiered"
    ck.mode = mode

    pins = cfg.cag.pinned
    candidates = [(r, rel, doc) for rel, doc in loaded
                  if (r := _matches(rel, doc.source, pins)) is not None]
    auto = False
    if not candidates and mode == "tiered" and pins:
        # The configured patterns match nothing (the default "faq*" never matches scraped
        # "pages-..." files): pin the pages customers ask about most, so "what is <company>",
        # contact and policy questions always have their page in context.
        candidates = [(r, rel, doc) for rel, doc in loaded
                      if (r := _matches(rel, doc.source, AUTO_PIN)) is not None]
        auto = bool(candidates)
    if mode == "full":
        # Everything, most-asked first (pins, then key pages, then the rest by path): the start
        # of a long prompt is where facts are found most reliably.
        def rank(rel: str, doc) -> int:
            r = _matches(rel, doc.source, pins)
            if r is not None:
                return r
            a = _matches(rel, doc.source, AUTO_PIN)
            return len(pins) + (a if a is not None else len(AUTO_PIN))

        candidates = [(rank(rel, doc), rel, doc) for rel, doc in loaded]
    candidates.sort(key=lambda t: (t[0], t[1]))

    cap = cfg.cag.full_max_tokens if mode == "full" else cfg.cag.max_tokens
    budget = cap * CHARS_PER_TOKEN
    parts: list[str] = []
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
    if mode == "full" and ck.dropped:
        # Not everything fit: the <cached_document> wrappers pushed a corpus just under
        # full_max_tokens over it, or mode: full was set on a bigger corpus. "full" promises the
        # model sees every document; here it doesn't, so the turn runs tiered: the dropped
        # documents go to the catalog and their search hits are sent as normal sources.
        ck.mode = "tiered"

    # Shelf 2: every readable document not on shelf 1, numbered by path (stable ids).
    core = set(ck.sources)
    rest = [LibraryDoc(id=f"d{i}", source=doc.source, title=doc.title or Path(rel).stem, text=doc.text,
                       headings=_headings(doc.text, doc.title or ""))
            for i, (rel, doc) in enumerate(loaded, 1) if doc.source not in core]
    if rest:
        _strip_boilerplate(rest)
        ck.catalog, listed = _catalog(rest, cfg.cag.catalog_max_tokens)
        ck.library = {d.id: d for d in listed}
    ck.catalog_terms = frozenset(content_terms(ck.catalog))
    ck.terms = frozenset(content_terms(ck.text)) | ck.catalog_terms

    if ck.dropped:
        ck.warnings.append(f"CAG cap of {cap} tokens reached; not cached (listed in the catalog and "
                           f"searched by RAG): {', '.join(ck.dropped)}")
    if mode == "full" and ck.mode == "tiered":
        ck.warnings.append(f"Full mode: the documents need more than cag.full_max_tokens ({cap}); running "
                           "tiered. Raise cag.full_max_tokens to cache every document.")
    if auto:
        ck.warnings.append(f"CAG: no documents match pinned patterns {pins}; "
                           f"auto-pinned key pages: {', '.join(ck.sources)}")
    elif mode == "tiered" and not candidates:
        ck.warnings.append(f"CAG: no documents match pinned patterns {pins}")
    _cache[key] = ck
    if len(_cache) > 64:
        _cache.pop(next(iter(_cache)))
    return ck


def _best_paragraphs(text: str, query: str, budget: int) -> str:
    """The paragraphs of a long document that share the most words with the question, in their
    original order, up to budget characters. The first paragraph (title, intro) always comes."""
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return text[:budget]
    q = content_terms(query)
    order = sorted(range(1, len(paras)), key=lambda i: (-len(q & content_terms(paras[i])), i))
    keep, used = {0}, len(paras[0])
    for i in order:
        if used + len(paras[i]) + 2 > budget:
            continue
        keep.add(i)
        used += len(paras[i]) + 2
    out, prev = [], -1
    for i in sorted(keep):
        if prev >= 0 and i != prev + 1:
            out.append("[...]")
        out.append(paras[i][:budget])
        prev = i
    return "\n\n".join(out)


def open_documents(ck: CachedKnowledge, ids: list[str], query: str, max_tokens: int) -> list[tuple[LibraryDoc, str]]:
    """Shelf 4: the catalog documents the model asked for, with the text to send. Unknown ids
    (anything not in the catalog) are ignored, so the model cannot open arbitrary files.
    A document over the budget sends the paragraphs closest to the question."""
    budget = max_tokens * CHARS_PER_TOKEN
    out: list[tuple[LibraryDoc, str]] = []
    for raw in dict.fromkeys(str(i).strip().strip("[]").lower() for i in ids):
        doc = ck.library.get(raw)
        if doc is None or budget <= 200 or len(out) == MAX_OPEN_DOCS:
            continue
        text = doc.text if len(doc.text) <= budget else _best_paragraphs(doc.text, query, budget)
        budget -= len(text)
        out.append((doc, text))
    return out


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

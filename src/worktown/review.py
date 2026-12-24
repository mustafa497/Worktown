"""Chunk review: see every chunk before customers do, with likely problems
flagged, a test search that shows what the bot would retrieve and decide, and per-chunk edits
or exclusions that survive rebuilds.

Overrides live in clients/<id>/chunk_overrides.yaml, keyed by the chunk's content hash
(source + position + text, so the same chunk gets the same hash on every rebuild):

    overrides:
      3f9c...:
        action: exclude          # or: edit
        text: "corrected body"   # edit only; the heading-path first line is kept
        source: https://acme.pk/  # the document it came from
        heading: Our coaches
        note: students listed as coaches

When the source document changes so a hash is no longer produced, the override is reported as
stale and is not applied: an edit written for old text must not silently land on new text.
Edits and exclusions made through the API take effect at once (only that chunk is re-embedded);
hand edits to the file take effect in search on the next Build.

Search is only one way a chunk reaches the model: small companies have every document in the
cached prompt, larger ones the pinned documents, the catalog and the documents the model opens
(cag.py). reviewed_text applies the same overrides there, so an excluded chunk is gone from all.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from .config import ClientConfig
from .embed import windows
from .interfaces import Chunk, Document

OVERRIDES_FILE = "chunk_overrides.yaml"
SHORT_CHARS = 80
_PLACEHOLDER = re.compile(r"lorem ipsum|dolor sit amet|\[FILL:|TODO\b|placeholder", re.I)
_PIPE_ROW = re.compile(r"^[^|\n]+(\|[^|\n]+){2,}$")  # "a | b | c": cells without their headers

FLAG_TEXT = {
    "duplicate": "same text as another chunk (only the best-ranked copy is ever used)",
    "short": f"under {SHORT_CHARS} characters: too little to be found or to answer from",
    "heading_only": "a heading with no text under it",
    "no_company": "first line does not name the company",
    "placeholder": "placeholder or unfinished text",
    "row_missing_headers": "table row without its column names",
}


# ---- overrides ---------------------------------------------------------------------------

def overrides_path(cfg: ClientConfig) -> Path:
    return cfg.dir / OVERRIDES_FILE


def load_overrides(cfg: ClientConfig) -> dict[str, dict]:
    p = overrides_path(cfg)
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = {}
    for h, o in (raw.get("overrides") or {}).items():
        if isinstance(o, dict) and o.get("action") in ("edit", "exclude"):
            out[str(h)] = o
    return out


def save_overrides(cfg: ClientConfig, ov: dict[str, dict]) -> None:
    p = overrides_path(cfg)
    if not ov:
        p.unlink(missing_ok=True)
        return
    p.write_text(yaml.safe_dump({"overrides": ov}, sort_keys=False, allow_unicode=True), encoding="utf-8")


def overrides_key(ov: dict[str, dict], source: str) -> str:
    """Part of a document's index key: a changed override re-chunks that document on the next
    Build. An entry written by hand without a source counts for every document."""
    mine = {h: [o["action"], o.get("text")] for h, o in ov.items() if o.get("source") in (source, None, "")}
    return hashlib.sha256(json.dumps(mine, sort_keys=True, default=str).encode()).hexdigest() if mine else ""


def edited_text(chunk_text: str, body: str) -> str:
    """Keep the heading-path first line; replace the body."""
    head = chunk_text.split("\n", 1)[0]
    return f"{head}\n{body.strip()}"


def apply_overrides(chunks: list[Chunk], ov: dict[str, dict]) -> tuple[list[Chunk], set[str]]:
    """Drop excluded chunks, rewrite edited ones (same hash, so the override keeps matching).
    Returns the chunks to index and the hashes that matched an override."""
    kept, applied = [], set()
    for c in chunks:
        o = ov.get(c.content_hash)
        if o is None:
            kept.append(c)
            continue
        applied.add(c.content_hash)
        if o["action"] == "edit" and str(o.get("text") or "").strip():
            c.text = edited_text(c.text, o["text"])
            kept.append(c)
    return kept, applied


def chunks_now(cfg: ClientConfig, doc: Document) -> list[Chunk]:
    """The chunks a Build makes of this document now, before overrides (no embedding: cheap)."""
    from .ingest.chunker import chunk_document, doc_type

    return chunk_document(doc, cfg.client_id, cfg.retrieval.chunk_size, cfg.retrieval.chunk_overlap,
                          company=cfg.identity.company_name, kind=doc_type(doc, cfg.doc_types))


def reviewed_text(cfg: ClientConfig, doc: Document, ov: dict[str, dict]) -> str:
    """A document's text with its overrides applied, for the places that use whole documents.
    Without a matching override it is the text itself; otherwise it is put back together from
    the chunks that remain, each under its heading path."""
    if not ov:
        return doc.text
    kept, applied = apply_overrides(chunks_now(cfg, doc), ov)
    if not applied:
        return doc.text
    if not kept:
        return ""
    out, last = [f"# {doc.title}"], ""
    for c in kept:
        path = c.text.split("\n", 1)[0].partition(" > ")[2]
        if path and path != last:
            out.append(f"## {path}")
        last = path
        out.append(_body(c))
    return "\n\n".join(out)


# ---- flags -------------------------------------------------------------------------------

def _body(c: Chunk) -> str:
    return c.text.split("\n", 1)[1].strip() if "\n" in c.text else ""


def flags(chunks: list[Chunk], company: str = "") -> dict[str, list[str]]:
    """content_hash -> problems worth a reviewer's look first (see FLAG_TEXT)."""
    from .ingest.chunker import is_row_line

    seen: dict[str, str] = {}
    out: dict[str, list[str]] = {}
    for c in chunks:
        f: list[str] = []
        body = _body(c)
        norm = " ".join(body.lower().split())
        if norm and norm in seen:
            f.append("duplicate")
        else:
            seen.setdefault(norm, c.content_hash)
        if not body or body.strip() == c.heading.strip():
            f.append("heading_only")
        elif len(body) < SHORT_CHARS and not is_row_line(body):
            f.append("short")
        if company.strip() and company.strip().lower() not in c.text.split("\n", 1)[0].lower():
            f.append("no_company")
        if _PLACEHOLDER.search(body):
            f.append("placeholder")
        if any(_PIPE_ROW.match(ln.strip()) for ln in body.split("\n")):
            f.append("row_missing_headers")
        if f:
            out[c.content_hash] = f
    return out


# ---- listing -----------------------------------------------------------------------------

def _current_hashes(cfg: ClientConfig) -> set[str]:
    """Hashes the chunker produces now, over every document."""
    from .ingest.loaders import UnreadableDocument, load_path
    from .ingest.pipeline import _doc_files

    out: set[str] = set()
    for p in _doc_files(cfg.docs_dir):
        try:
            # parse_pdf=False: runs in the API process; uses the layout text the last Build saved
            doc = load_path(p, cfg.docs_dir, pdf_parser=cfg.pdf_parser, parse_pdf=False)
        except UnreadableDocument:
            continue
        out.update(c.content_hash for c in chunks_now(cfg, doc))
    return out


def override_status(cfg: ClientConfig) -> list[dict]:
    ov = load_overrides(cfg)
    current = _current_hashes(cfg) if ov else set()
    return [{"hash": h, **o, "stale": h not in current} for h, o in ov.items()]


def list_chunks(cfg: ClientConfig, store, source: str | None = None, flagged_only: bool = False) -> dict:
    chunks = store.chunks(cfg.client_id, source)
    fl = flags(store.chunks(cfg.client_id) if source else chunks, cfg.identity.company_name)
    ov = load_overrides(cfg)
    by_source: dict[str, dict] = {}
    for c in chunks:
        f = fl.get(c.content_hash, [])
        if flagged_only and not f:
            continue
        s = by_source.setdefault(c.source, {"source": c.source, "title": c.title, "doc_type": c.doc_type,
                                            "chunks": [], "flagged": 0})
        s["flagged"] += bool(f)
        s["chunks"].append({
            "hash": c.content_hash, "id": c.id, "ordinal": c.ordinal, "heading": c.heading,
            "heading_path": c.text.split("\n", 1)[0], "doc_type": c.doc_type, "chars": len(c.text),
            "windows": len(windows(c.text)), "text": c.text, "flags": f,
            "override": ov.get(c.content_hash, {}).get("action"),
        })
    srcs = sorted(by_source.values(), key=lambda s: (-s["flagged"], s["source"]))
    return {"sources": srcs, "flag_text": FLAG_TEXT, "overrides": override_status(cfg),
            "total": len(chunks), "flagged": sum(s["flagged"] for s in srcs)}


def _repeated_in(store, c: Chunk) -> str | None:
    """The next chunk, when it opens by repeating the end of this one (chunk overlap)."""
    nxt = next((x for x in store.chunks(c.tenant_id, c.source) if x.ordinal == c.ordinal + 1), None)
    if nxt is None or "\n\n" not in _body(nxt):
        return None
    first = " ".join(_body(nxt).split("\n\n", 1)[0].split())
    return nxt.content_hash if " ".join(_body(c).split()).endswith(first) else None


# ---- actions -----------------------------------------------------------------------------

def set_override(cfg: ClientConfig, store, embedder, content_hash: str, action: str, text: str = "",
                 note: str = "") -> dict:
    """Edit or exclude one chunk now (only that chunk is re-embedded) and record it so the
    next rebuild keeps it. The answer says whether search changed at once (`applied`; a chunk
    that was excluded before comes back edited on the next Build) and names the next chunk if it
    repeats the end of this one (`repeated_in`), since the same mistake may be there too."""
    if action not in ("edit", "exclude"):
        raise ValueError("action must be 'edit' or 'exclude'")
    if action == "edit" and not text.strip():
        raise ValueError("an edit needs text")
    c = store.chunk_by_hash(cfg.client_id, content_hash)
    ov = load_overrides(cfg)
    if c is None and content_hash not in ov:
        raise KeyError(content_hash)
    entry = {"action": action, "source": c.source if c else ov[content_hash].get("source", ""),
             "heading": c.heading if c else ov[content_hash].get("heading", "")}
    if action == "edit":
        entry["text"] = text.strip()
    if note.strip():
        entry["note"] = note.strip()
    ov[content_hash] = entry
    save_overrides(cfg, ov)
    repeated = _repeated_in(store, c) if c is not None else None
    if c is not None:
        # The index no longer holds what the last Build recorded: without this, an override set
        # and removed between two Builds would look "unchanged" and never be undone.
        store.invalidate_source(cfg.client_id, c.source)
        if action == "exclude":
            store.delete_chunk(cfg.client_id, content_hash)
        else:
            c.text = edited_text(c.text, text)
            store.replace_chunk(cfg.client_id, c, embedder.embed([c.text])[0])
    return {"hash": content_hash, **entry, "applied": c is not None, "repeated_in": repeated}


def remove_override(cfg: ClientConfig, content_hash: str) -> bool:
    """Forget an override. The next Build re-chunks its document, which brings the original
    chunk back to search."""
    ov = load_overrides(cfg)
    if ov.pop(content_hash, None) is None:
        return False
    save_overrides(cfg, ov)
    return True


# ---- test search -------------------------------------------------------------------------

def debug_search(cfg: ClientConfig, question: str, store=None, embedder=None, reranker=None) -> dict:
    """The real retrieval path for one question, with every number the decision rests on:
    search_query -> business_query -> hybrid (RRF) -> dedupe -> rerank -> answer gate.
    Uses no history (a first message), calls no model, traces nothing. Live sources are not
    fetched: with them the bot may also answer what is handed off here."""
    from .cag import load_cached_knowledge
    from .harness import guardrails as g
    from .harness.harness import answer_gate, search_query, select_passages
    from .retrieval import RERANK_CANDIDATES, _AUTO, business_query, retrieve

    language = g.detect_language(question)
    query = search_query(question, [])
    about_us = business_query(query, cfg.identity.company_name)
    hits = retrieve(cfg, query, store=store, embedder=embedder, named_query=about_us,
                    top_k=max(cfg.retrieval.top_k, RERANK_CANDIDATES),
                    reranker=_AUTO if reranker is None else reranker)
    top_k = hits[:cfg.retrieval.top_k]
    cached = load_cached_knowledge(cfg)
    gate = answer_gate(cfg, query, top_k, cached, language, about_us)
    sent = {h.chunk.content_hash for h in select_passages(top_k, cached, language, gate["rerank"])}
    # Messages the bot settles before it searches (same order as run_turn).
    early = ("greeting" if g.is_greeting(question)
             else "asked for a person" if cfg.handoff.enabled and g.wants_human(question, cfg.handoff.keywords)
             else "blocked topic" if g.blocked_topic(question, cfg.topics.never_answer) else None)
    if early:
        decision = "greeting" if early == "greeting" else "hand off"
    else:
        decision = "answer" if top_k and gate["confident"] else "hand off"
    rows = []
    for i, h in enumerate(hits):
        in_k = i < cfg.retrieval.top_k
        rows.append({"rank": i + 1, "hash": h.chunk.content_hash, "source": h.chunk.source,
                     "heading": h.chunk.heading, "doc_type": h.chunk.doc_type,
                     "preview": h.chunk.text[:300], "rrf": round(h.score, 5),
                     "similarity": round(h.vector_score, 4), "keyword_rank": h.keyword_rank,
                     "vector_rank": h.vector_rank,
                     "rerank": None if h.rerank_score is None else round(h.rerank_score, 4),
                     "in_top_k": in_k,
                     "sent_to_model": decision == "answer" and h.chunk.content_hash in sent,
                     "in_cached_prompt": h.chunk.source in cached.sources})
    return {"question": question, "language": language, "searched": query, "named_query": about_us,
            "decision": decision, "settled_before_search": early, "mode": cached.mode, "gate": gate, "candidates": rows}

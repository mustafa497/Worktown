"""Ingest pipeline: docs/ -> load -> chunk -> embed -> index.

Idempotent and incremental (by document hash). Yields progress events that the
API streams over SSE to drive the build animation in the UI.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np

from ..config import ClientConfig
from ..embed import get_embedder
from ..review import apply_overrides, load_overrides, overrides_key
from ..store import SqliteStore, get_store
from .chunker import CHUNKER_VERSION, chunk_document, doc_type
from .loaders import SUPPORTED, UnreadableDocument, load_path, release_layout_model

Event = dict


def _doc_files(docs_dir: Path) -> list[Path]:
    if not docs_dir.exists():
        return []
    return sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def project_2d(vectors: np.ndarray) -> np.ndarray:
    """PCA to 2D, scaled to [-1, 1]. Used only for the visualisation."""
    if len(vectors) == 0:
        return np.zeros((0, 2))
    if len(vectors) < 3:
        return np.zeros((len(vectors), 2))
    x = vectors - vectors.mean(axis=0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    p = x @ vt[:2].T
    p /= np.abs(p).max(axis=0, keepdims=True) + 1e-9
    return p


def refresh_json_sources(cfg: ClientConfig) -> Iterator[Event]:
    """Fetch each `json_sources` URL and save it as docs/web/json-<name>.md, so Build always
    indexes the site's current API data. On failure the previous file is kept."""
    from .jsondocs import fetch_json, json_to_markdown, slug

    out = cfg.docs_dir / "web"
    for src in cfg.json_sources:
        try:
            md = json_to_markdown(fetch_json(src.url), title=src.title or src.name,
                                  item_title=src.item_title, drop=src.drop)
        except Exception as e:  # network, bad JSON, private host: keep the last good copy
            yield {"stage": "error", "source": src.url, "reason": f"JSON source not refreshed: {e}"[:200]}
            continue
        if not md.strip():
            yield {"stage": "skip", "source": src.url, "reason": "JSON source returned no data"}
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / f"json-{slug(src.name)}.md").write_text(
            f"<!-- source: {src.url} -->\n# {src.title or src.name}\n\n{md}\n", encoding="utf-8")


def run_ingest(cfg: ClientConfig, store: SqliteStore | None = None, embedder=None) -> Iterator[Event]:
    store = store or get_store()
    tenant = cfg.client_id
    yield from refresh_json_sources(cfg)
    files = _doc_files(cfg.docs_dir)
    yield {"stage": "start", "files": len(files)}
    if not files:
        yield {"stage": "done", "stats": store.stats(tenant), "points": [], "warnings": ["no documents yet"]}
        return

    embedder = embedder or get_embedder()
    yield {"stage": "model", "embedder": embedder.name, "dim": embedder.dim}

    present: set[str] = set()
    warnings: list[str] = []
    known_chunks = {s["source"]: s["chunks"] for s in store.sources(tenant)}
    seen_doc_hashes: dict[str, str] = {}
    try:
        yield from _index_files(cfg, store, embedder, files, present, warnings, known_chunks,
                                seen_doc_hashes)
    finally:  # also when the Build stream is closed early
        release_layout_model()  # the layout model (~1.2 GB) must not stay in the API process

    # Remove sources whose files were deleted.
    for s in store.sources(tenant):
        if s["source"] not in present:
            store.delete_source(tenant, s["source"])
            yield {"stage": "remove", "source": s["source"]}

    # CAG: which documents ride in the cached prompt (the rest are RAG-only).
    from ..cag import load_cached_knowledge

    cached = load_cached_knowledge(cfg)
    warnings.extend(cached.warnings)
    yield {"stage": "cag", "sources": cached.sources, "tokens": cached.tokens,
           "dropped": cached.dropped, "cap": cfg.cag.max_tokens, "enabled": cfg.cag.enabled,
           # Progressive disclosure: "full" (whole corpus cached) or "tiered" (pins + catalog + RAG).
           "mode": cached.mode, "corpus_tokens": cached.corpus_tokens,
           "catalog": [{"id": d.id, "source": d.source, "title": d.title} for d in cached.library.values()]}

    sample = store.sample_chunks(tenant, limit=400)
    pts = project_2d(np.vstack([s["vector"] for s in sample])) if sample else np.zeros((0, 2))
    points = [{"id": s["id"], "source": s["source"], "heading": s["heading"],
               "cached": s["source"] in cached.sources,
               "x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for s, p in zip(sample, pts)]
    yield {"stage": "done", "stats": store.stats(tenant), "points": points, "warnings": warnings}


def _index_files(cfg: ClientConfig, store: SqliteStore, embedder, files: list[Path],
                 present: set[str], warnings: list[str], known_chunks: dict[str, int],
                 seen_doc_hashes: dict[str, str]) -> Iterator[Event]:
    """Load, chunk, embed and index each file; fills `present` and `warnings`."""
    tenant = cfg.client_id
    overrides = load_overrides(cfg)  # reviewer edits and exclusions, by chunk hash
    for path in files:
        try:
            doc = load_path(path, cfg.docs_dir, pdf_parser=cfg.pdf_parser)
        except UnreadableDocument as e:
            warnings.append(str(e))
            yield {"stage": "error", "source": path.name, "reason": str(e)}
            continue
        doc_hash = hashlib.sha256(doc.text.encode()).hexdigest()
        if doc_hash in seen_doc_hashes:  # not added to `present`, so its old chunks are removed below
            msg = f"{doc.source} duplicates {seen_doc_hashes[doc_hash]}; skipped"
            warnings.append(msg)
            yield {"stage": "skip", "source": doc.source, "reason": "duplicate"}
            continue
        seen_doc_hashes[doc_hash] = doc.source
        present.add(doc.source)
        warnings.extend(doc.warnings)  # e.g. layout PDF parser fell back to plain text
        yield {"stage": "load", "source": doc.source, "kind": doc.kind, "chars": len(doc.text),
               "title": doc.title}

        # The skip key covers everything that shapes the index, not just the text: changing
        # chunk_size/overlap in client.yaml, the chunker, or the embedding model re-indexes the
        # doc (mixing vectors from two models would make search return noise or crash).
        # Its type and the reviewer's overrides for it count too.
        kind = doc_type(doc, cfg.doc_types)
        index_key = hashlib.sha256(f"{CHUNKER_VERSION}\x00{kind}\x00{overrides_key(overrides, doc.source)}"
                                   f"\x00{cfg.retrieval.chunk_size}\x00"
                                   f"{cfg.retrieval.chunk_overlap}\x00{embedder.name}\x00{embedder.dim}"
                                   f"\x00{cfg.identity.company_name}\x00{doc.text}".encode()).hexdigest()
        if store.source_hash(tenant, doc.source) == index_key:
            yield {"stage": "skip", "source": doc.source, "reason": "unchanged",
                   "chunks": known_chunks.get(doc.source, 0)}
            continue

        chunks = chunk_document(doc, tenant, cfg.retrieval.chunk_size, cfg.retrieval.chunk_overlap,
                                company=cfg.identity.company_name, kind=kind)
        chunks, applied = apply_overrides(chunks, overrides)
        if applied:
            yield {"stage": "overrides", "source": doc.source, "applied": len(applied)}
        lost = sum(1 for h, o in overrides.items() if o.get("source") == doc.source and h not in applied)
        if lost:  # the document changed under them: a fix written for old text is not applied
            warnings.append(f"{doc.source}: {lost} chunk override(s) no longer match its text; review them again")
        yield {"stage": "chunk", "source": doc.source, "chunks": len(chunks), "doc_type": kind,
               "samples": [c.text[:160] for c in chunks[:3]]}

        vecs = []
        batch = 16
        for i in range(0, len(chunks), batch):
            vecs.append(embedder.embed([c.text for c in chunks[i:i + batch]]))
            yield {"stage": "embed", "source": doc.source, "done": min(i + batch, len(chunks)),
                   "total": len(chunks)}
        vectors = np.vstack(vecs) if vecs else np.zeros((0, embedder.dim), dtype=np.float32)

        store.delete_source(tenant, doc.source)
        added = store.upsert(tenant, chunks, vectors)
        store.record_source(tenant, doc.source, doc.kind, index_key, len(chunks))
        yield {"stage": "index", "source": doc.source, "added": added}

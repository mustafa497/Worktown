"""SQLite store: chunks + FTS5 keyword index + float32 vectors, one file.

Every row and every query carries tenant_id. Swap for PgVectorStore behind the
VectorStore protocol when you outgrow a single file.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from .config import DATA_DIR
from .interfaces import Chunk
from .text import content_terms

SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  source TEXT NOT NULL,
  title TEXT NOT NULL,
  heading TEXT NOT NULL,
  text TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  content_hash TEXT NOT NULL,
  vector BLOB NOT NULL,
  created_at REAL NOT NULL,
  doc_type TEXT NOT NULL DEFAULT 'text',
  UNIQUE(tenant_id, content_hash)
);
CREATE INDEX IF NOT EXISTS chunks_tenant ON chunks(tenant_id);
CREATE INDEX IF NOT EXISTS chunks_tenant_source ON chunks(tenant_id, source);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, heading, title, tenant_id UNINDEXED, content='chunks', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text, heading, title, tenant_id)
  VALUES (new.id, new.text, new.heading, new.title, new.tenant_id);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading, title, tenant_id)
  VALUES ('delete', old.id, old.text, old.heading, old.title, old.tenant_id);
END;
CREATE TABLE IF NOT EXISTS sources (
  tenant_id TEXT NOT NULL,
  source TEXT NOT NULL,
  kind TEXT NOT NULL,
  doc_hash TEXT NOT NULL,
  chunks INTEGER NOT NULL,
  updated_at REAL NOT NULL,
  PRIMARY KEY (tenant_id, source)
);
CREATE TABLE IF NOT EXISTS traces (
  id INTEGER PRIMARY KEY,
  tenant_id TEXT NOT NULL,
  channel TEXT NOT NULL,
  user_ref TEXT NOT NULL,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  outcome TEXT NOT NULL,
  language TEXT NOT NULL,
  model TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  top_score REAL NOT NULL,
  chunks_json TEXT NOT NULL,
  latency_ms INTEGER NOT NULL,
  input_tokens INTEGER NOT NULL,
  output_tokens INTEGER NOT NULL,
  cost_usd REAL NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_tenant_time ON traces(tenant_id, created_at);
CREATE TABLE IF NOT EXISTS messages (
  tenant_id TEXT NOT NULL,
  user_ref TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_user ON messages(tenant_id, user_ref, created_at);
CREATE TABLE IF NOT EXISTS seen_events (
  event_id TEXT PRIMARY KEY,
  created_at REAL NOT NULL
);
"""

_WORD = re.compile(r"\w+", re.UNICODE)


def _fts_query(q: str) -> str:
    """Turn free text into a safe OR-query of quoted terms (no FTS syntax injection).

    Stopwords are dropped: "what is the..." would otherwise match every document.
    """
    terms = sorted(content_terms(q))[:24]
    return " OR ".join(f'"{t}"' for t in terms)


class SqliteStore:
    def __init__(self, path: Path | str | None = None):
        path = Path(path) if path else DATA_DIR / "worktown.db"
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(chunks)")}
        if "doc_type" not in cols:  # databases created before per-type chunking
            with self.conn:
                self.conn.execute("ALTER TABLE chunks ADD COLUMN doc_type TEXT NOT NULL DEFAULT 'text'")
        self._cache: dict[str, tuple[np.ndarray, list[int]]] = {}

    # ---- writes ------------------------------------------------------
    def upsert(self, tenant_id: str, chunks: list[Chunk], vectors: np.ndarray) -> int:
        added = 0
        now = time.time()
        with self._lock, self.conn:
            for c, v in zip(chunks, vectors):
                cur = self.conn.execute(
                    "INSERT OR IGNORE INTO chunks(tenant_id, source, title, heading, text, ordinal,"
                    " content_hash, vector, created_at, doc_type) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (tenant_id, c.source, c.title, c.heading, c.text, c.ordinal, c.content_hash,
                     np.asarray(v, dtype=np.float32).tobytes(), now, c.doc_type),
                )
                added += cur.rowcount
        self._cache.pop(tenant_id, None)
        return added

    def delete_source(self, tenant_id: str, source: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM chunks WHERE tenant_id=? AND source=?", (tenant_id, source))
            self.conn.execute("DELETE FROM sources WHERE tenant_id=? AND source=?", (tenant_id, source))
        self._cache.pop(tenant_id, None)

    def delete_chunk(self, tenant_id: str, content_hash: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("DELETE FROM chunks WHERE tenant_id=? AND content_hash=?", (tenant_id, content_hash))
        self._cache.pop(tenant_id, None)

    def replace_chunk(self, tenant_id: str, chunk: Chunk, vector: np.ndarray) -> None:
        """New text and vector for one chunk, same hash (review edits: nothing else re-embeds)."""
        with self._lock:
            self.delete_chunk(tenant_id, chunk.content_hash)
            self.upsert(tenant_id, [chunk], np.asarray([vector], dtype=np.float32))

    def invalidate_source(self, tenant_id: str, source: str) -> None:
        """Make the next ingest re-chunk this source even if its text did not change."""
        with self._lock, self.conn:
            self.conn.execute("UPDATE sources SET doc_hash='' WHERE tenant_id=? AND source=?", (tenant_id, source))

    def chunks(self, tenant_id: str, source: str | None = None) -> list[Chunk]:
        q, args = "SELECT * FROM chunks WHERE tenant_id=?", [tenant_id]
        if source:
            q, args = q + " AND source=?", [*args, source]
        rows = self.conn.execute(q + " ORDER BY source, ordinal", args).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def chunk_by_hash(self, tenant_id: str, content_hash: str) -> Chunk | None:
        r = self.conn.execute("SELECT * FROM chunks WHERE tenant_id=? AND content_hash=?",
                              (tenant_id, content_hash)).fetchone()
        return self._row_to_chunk(r) if r else None

    def record_source(self, tenant_id: str, source: str, kind: str, doc_hash: str, n: int) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?)",
                (tenant_id, source, kind, doc_hash, n, time.time()),
            )

    def source_hash(self, tenant_id: str, source: str) -> str | None:
        row = self.conn.execute(
            "SELECT doc_hash FROM sources WHERE tenant_id=? AND source=?", (tenant_id, source)
        ).fetchone()
        return row["doc_hash"] if row else None

    def sources(self, tenant_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT source, kind, chunks, updated_at FROM sources WHERE tenant_id=? ORDER BY source",
            (tenant_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ---- reads -------------------------------------------------------
    @staticmethod
    def _row_to_chunk(r: sqlite3.Row) -> Chunk:
        return Chunk(tenant_id=r["tenant_id"], source=r["source"], title=r["title"],
                     heading=r["heading"], text=r["text"], ordinal=r["ordinal"],
                     content_hash=r["content_hash"], id=r["id"],
                     doc_type=r["doc_type"] if "doc_type" in r.keys() else "text")

    def keyword_search(self, tenant_id: str, query: str, k: int) -> list[tuple[Chunk, float]]:
        fq = _fts_query(query)
        if not fq:
            return []
        rows = self.conn.execute(
            "SELECT c.*, bm25(chunks_fts) AS s FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid"
            " WHERE chunks_fts MATCH ? AND c.tenant_id = ? ORDER BY s LIMIT ?",
            (fq, tenant_id, k),
        ).fetchall()
        return [(self._row_to_chunk(r), -float(r["s"])) for r in rows]

    def _matrix(self, tenant_id: str) -> tuple[np.ndarray, list[int]]:
        if tenant_id not in self._cache:
            rows = self.conn.execute(
                "SELECT id, vector FROM chunks WHERE tenant_id=? ORDER BY id", (tenant_id,)
            ).fetchall()
            if rows:
                m = np.vstack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])
            else:
                m = np.zeros((0, 1), dtype=np.float32)
            self._cache[tenant_id] = (m, [r["id"] for r in rows])
        return self._cache[tenant_id]

    def vector_search(self, tenant_id: str, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        m, ids = self._matrix(tenant_id)
        if not ids:
            return []
        sims = m @ np.asarray(vector, dtype=np.float32)
        top = np.argsort(-sims)[:k]
        wanted = [ids[i] for i in top]
        rows = {r["id"]: r for r in self.conn.execute(
            f"SELECT * FROM chunks WHERE tenant_id=? AND id IN ({','.join('?' * len(wanted))})",
            (tenant_id, *wanted),
        ).fetchall()}
        return [(self._row_to_chunk(rows[ids[i]]), float(sims[i])) for i in top if ids[i] in rows]

    def similarities(self, tenant_id: str, chunk_ids: list[int], vector: np.ndarray) -> dict[int, float]:
        """Cosine of stored chunk vectors to `vector`, without re-embedding (tenant-scoped)."""
        m, ids = self._matrix(tenant_id)
        pos = {cid: i for i, cid in enumerate(ids)}
        q = np.asarray(vector, dtype=np.float32)
        return {cid: float(m[pos[cid]] @ q) for cid in chunk_ids if cid in pos}

    def stats(self, tenant_id: str) -> dict:
        r = self.conn.execute(
            "SELECT COUNT(*) n, COUNT(DISTINCT source) s FROM chunks WHERE tenant_id=?", (tenant_id,)
        ).fetchone()
        return {"chunks": r["n"], "sources": r["s"]}

    def sample_chunks(self, tenant_id: str, limit: int = 40) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, source, heading, substr(text,1,240) AS preview, vector FROM chunks"
            " WHERE tenant_id=? ORDER BY id LIMIT ?", (tenant_id, limit),
        ).fetchall()
        return [{"id": r["id"], "source": r["source"], "heading": r["heading"],
                 "preview": r["preview"], "vector": np.frombuffer(r["vector"], dtype=np.float32)}
                for r in rows]

    # ---- traces / sessions / dedupe ----------------------------------
    def add_trace(self, **t) -> int:
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT INTO traces(tenant_id, channel, user_ref, question, answer, outcome, language,"
                " model, prompt_version, top_score, chunks_json, latency_ms, input_tokens,"
                " output_tokens, cost_usd, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (t["tenant_id"], t["channel"], t["user_ref"], t["question"], t["answer"], t["outcome"],
                 t["language"], t["model"], t["prompt_version"], t["top_score"],
                 json.dumps(t["chunks"], ensure_ascii=False), t["latency_ms"], t["input_tokens"],
                 t["output_tokens"], t["cost_usd"], time.time()),
            )
        return cur.lastrowid

    def traces(self, tenant_id: str, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM traces WHERE tenant_id=? ORDER BY id DESC LIMIT ?", (tenant_id, limit)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["chunks"] = json.loads(d.pop("chunks_json"))
            out.append(d)
        return out

    def spend_since(self, tenant_id: str, since: float) -> float:
        r = self.conn.execute(
            "SELECT COALESCE(SUM(cost_usd),0) c FROM traces WHERE tenant_id=? AND created_at>=?",
            (tenant_id, since),
        ).fetchone()
        return float(r["c"])

    def add_message(self, tenant_id: str, user_ref: str, role: str, content: str) -> None:
        with self._lock, self.conn:
            self.conn.execute("INSERT INTO messages VALUES (?,?,?,?,?)",
                              (tenant_id, user_ref, role, content, time.time()))

    def history(self, tenant_id: str, user_ref: str, ttl_s: int = 6 * 3600, limit: int = 8) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE tenant_id=? AND user_ref=? AND created_at>=?"
            " ORDER BY created_at DESC LIMIT ?",
            (tenant_id, user_ref, time.time() - ttl_s, limit),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def first_time_seen(self, event_id: str) -> bool:
        """Webhook retry dedupe. True the first time an event id is seen."""
        with self._lock, self.conn:
            cur = self.conn.execute("INSERT OR IGNORE INTO seen_events VALUES (?,?)",
                                    (event_id, time.time()))
        return cur.rowcount == 1


_store: SqliteStore | None = None


def get_store() -> SqliteStore:
    global _store
    if _store is None:
        _store = SqliteStore()
    return _store

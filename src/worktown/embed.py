"""Embedders. Default: local multilingual model via fastembed (EN / Urdu / Roman Urdu).

HashEmbedder is a deterministic, dependency-free fallback used in tests and when
WORKTOWN_EMBEDDER=hash. It is lexical only, not semantic.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
from functools import lru_cache
from typing import Sequence

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


# The model reads 128 tokens (~350-500 chars) and silently drops the rest; chunks are up to 900
# chars. Truncated, sentences from the second half of a chunk found their chunk 53-64% of the
# time (liberty-books, better-call-bot); embedding the chunk in windows and averaging, 86-89%
# (first-half sentences: 0.86-0.95 -> 0.82-0.90). Smaller chunks did worse overall.
WINDOW_CHARS = 320
WINDOW_STEP = 270


def windows(text: str) -> list[str]:
    """A long chunk as overlapping windows, each starting with the chunk's heading-path line."""
    if len(text) <= WINDOW_CHARS + 60:
        return [text]
    head, _, body = text.partition("\n")
    return [f"{head}\n{body[i:i + WINDOW_CHARS]}" for i in range(0, len(body), WINDOW_STEP)
            if body[i:i + WINDOW_CHARS].strip()] or [text]


@contextlib.contextmanager
def onnx_no_spin():
    """ONNX sessions created inside this block don't busy-wait. By default each session's threads
    spin on the CPU for a while after a run; with the embedder and the reranker in one process,
    the embedder's spinning threads starved the reranker that runs right after it: 12 candidates
    took ~1.55 s instead of ~0.64 s (laptop, 12 cores, measured 2026-12-06). The query embedding
    also got faster (~75 -> ~25 ms). Vectors and scores are unchanged."""
    import onnxruntime as ort

    real = ort.SessionOptions

    def options():
        so = real()
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        return so

    ort.SessionOptions = options
    try:
        yield
    finally:
        ort.SessionOptions = real


class FastEmbedder:
    def __init__(self, model: str = DEFAULT_MODEL):
        from fastembed import TextEmbedding  # imported lazily: heavy

        self.name = f"{model}+windows"  # new name: indexes built with truncated vectors re-embed
        with onnx_no_spin():
            self._m = TextEmbedding(model_name=model)
        self.dim = len(next(iter(self._m.embed(["dim probe"]))))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        parts = [windows(t) for t in texts]
        flat = [w for p in parts for w in p]
        vecs = _normalise(np.array(list(self._m.embed(flat, batch_size=32)), dtype=np.float32))
        out, i = [], 0
        for p in parts:  # one vector per text: the mean of its windows
            out.append(vecs[i:i + len(p)].mean(axis=0))
            i += len(p)
        return _normalise(np.array(out, dtype=np.float32))


class HashEmbedder:
    """Feature-hashed bag of words + char trigrams. Deterministic, offline."""

    def __init__(self, dim: int = 384):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = text.lower()
        feats = re.findall(r"\w+", t)
        feats += [t[i:i + 3] for i in range(max(0, len(t) - 2))]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        return v

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.vstack([self._vec(t) for t in texts]))


@lru_cache(maxsize=1)
def get_embedder():
    kind = os.environ.get("WORKTOWN_EMBEDDER", "fastembed")
    if kind == "hash":
        return HashEmbedder()
    return FastEmbedder(os.environ.get("WORKTOWN_EMBED_MODEL", DEFAULT_MODEL))

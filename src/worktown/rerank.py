"""Cross-encoder reranker: re-orders hybrid search results by reading question and chunk together.

Measured on the liberty-books golden set: hybrid search alone put the right page first 65% of
the time; reranking the top 12 with ms-marco-MiniLM-L-6 (80 MB, ~1 s on a laptop CPU) put it
first 100% of the time. Its score also separates relevant from off-topic far better than
embedding similarity, for English (it is an English model: Urdu / Roman Urdu are still
re-ordered, but their confidence decision stays on similarity).

WORKTOWN_RERANKER=none turns it off (tests, very small machines).
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model: str = DEFAULT_RERANKER):
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # lazy: heavy import

        from .embed import onnx_no_spin

        self.name = model
        with onnx_no_spin():  # see embed.onnx_no_spin: ~1.55 s -> ~0.64 s per question
            self._m = TextCrossEncoder(model_name=model)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        """Relevance 0..1 for each text (sigmoid of the cross-encoder logit)."""
        if not texts:
            return []
        return [1.0 / (1.0 + math.exp(-float(s))) for s in self._m.rerank(query, list(texts))]


@lru_cache(maxsize=1)
def get_reranker():
    name = os.environ.get("WORKTOWN_RERANKER", DEFAULT_RERANKER)
    if name.lower() in ("", "none", "off", "0"):
        return None
    try:
        return CrossEncoderReranker(name)
    except Exception:  # model unavailable (offline first run): search still works, unranked
        import logging

        logging.getLogger(__name__).exception("reranker %s unavailable; continuing without it", name)
        return None

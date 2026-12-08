"""Live data at question time (`live_sources` in client.yaml).

For facts that change by the hour (showtimes, seats, stock), a snapshot in the knowledge base
goes stale. When a question uses one of a live source's keywords, its JSON API is fetched now,
turned into readable text, and put into <sources> for this turn only: the model treats it as
reference data like any other source, and the grounding check accepts its numbers.

Deliberately simple routing (keywords, not model tool-calls): one predictable extra request,
no extra model round-trip. Results are cached for `cache_seconds`; if the API is down the last
good copy is used, and with none at all the bot falls back to the knowledge base.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime

from ..config import ClientConfig, LiveSource
from ..ingest.jsondocs import fetch_json, json_to_markdown

log = logging.getLogger(__name__)
_cache: dict[str, tuple[float, str, str]] = {}  # url -> (fetched_at epoch, stamp, markdown)


def matching_sources(cfg: ClientConfig, question: str) -> list[LiveSource]:
    q = question.lower()
    return [s for s in cfg.live_sources
            if any(re.search(rf"(?<!\w){re.escape(k.lower())}(?!\w)", q) for k in s.keywords if k.strip())]


def fetch_live(src: LiveSource) -> tuple[str, str]:
    """(markdown, fetched-at stamp). Fresh within cache_seconds; stale copy if the API fails."""
    now = time.time()
    hit = _cache.get(src.url)
    if hit and now - hit[0] < src.cache_seconds:
        return hit[2], hit[1]
    try:
        md = json_to_markdown(fetch_json(src.url, timeout=8.0), title=src.title or src.name,
                              item_title=src.item_title, drop=src.drop)[: src.max_chars]
    except Exception as e:
        log.warning("live source %s failed: %s", src.url, e)
        return (hit[2], hit[1]) if hit else ("", "")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    _cache[src.url] = (now, stamp, md)
    return md, stamp


def live_block(cfg: ClientConfig, question: str, fetch=None) -> str:
    """<source> blocks for every live source this question triggers ('' if none)."""
    fetch = fetch or fetch_live  # looked up at call time, so it can be swapped (tests, caching)
    blocks = []
    for s in matching_sources(cfg, question):
        md, stamp = fetch(s)
        if not stamp:  # never fetched: the knowledge base answers on its own
            continue
        # An empty list is itself the answer ("no tournaments are scheduled right now"), not a
        # missing source: without this block the bot handed such questions to a person.
        body = md or "(nothing is listed right now)"
        blocks.append(f'<source n="live" from="{s.url}" fetched="{stamp}">\n'
                      f"# {s.title or s.name} (live data fetched {stamp}; today is "
                      f"{datetime.now():%A %Y-%m-%d})\n{body}\n</source>")
    return "\n".join(blocks)

"""JSON API data -> readable markdown, for sites that load their content with JavaScript.

Many sites (cinema listings, menus, store finders) send an empty HTML shell and fill it from
their own JSON API, so the HTML scraper sees nothing. A client lists those API URLs in
client.yaml (`json_sources` for the knowledge base, `live_sources` for answers fetched at
question time); this module turns any JSON shape into markdown the bot can read: one
`## heading` per item and one `- Field: value` line per field. Media URLs, internal ids and
empty values are left out. No site-specific code: shape is detected, not configured.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx

from .loaders import clean_text, html_to_markdown

USER_AGENT = "WorktownBot/0.1 (+knowledge-base builder)"
# Field names that never help a customer: pictures, video, map coordinates, CMS drafts.
_MEDIA = re.compile(r"image|poster|backdrop|video|logo|thumbnail|icon|banner|embed|gallery|photo|seat_?map"
                    r"|latitude|longitude|draft|meta_?json", re.I)
# Internal identifiers: "id", "filmCode", "cinemaId", "session_id", CMS slugs (case-sensitive suffixes).
_INTERNAL = re.compile(r"^(id|uuid|hopk|slug)$|Id$|_id$|Code$|_code$")
# A value that is just a link to a picture or video.
_MEDIA_URL = re.compile(r"^https?://\S+(\.(jpe?g|png|gif|webp|svg|mp4|webm)(\?|$)|[?&](auto=format|fit=crop))", re.I)
_TITLE_KEYS = ("title", "name", "question", "heading", "label")
MAX_ITEMS = 200
MAX_DEPTH = 4


def _label(key: str) -> str:
    """'releaseDate' / 'release_date' -> 'Release date'."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(key)).replace("_", " ").strip()
    s = re.sub(r"\s+html$", "", s, flags=re.I)  # "content_html" -> "Content"
    return s[:1].upper() + s[1:].lower() if s else s


def _skip(key: str, drop: set[str]) -> bool:
    return key in drop or bool(_MEDIA.search(key)) or bool(_INTERNAL.search(key))


def _scalar(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    s = str(v).strip()
    if "<" in s and ">" in s and re.search(r"</?[a-z][^>]*>", s, re.I):  # CMS HTML -> text
        _, md = html_to_markdown(f"<body>{s}</body>")
        s = clean_text(md)
    return s


def _empty(v) -> bool:
    return v is None or v == "" or v == [] or v == {} or (isinstance(v, str) and bool(_MEDIA_URL.match(v)))


def _lines(obj, drop: set[str], depth: int, indent: str) -> list[str]:
    out: list[str] = []
    if depth > MAX_DEPTH:
        return out
    for k, v in obj.items():
        if _skip(str(k), drop) or _empty(v):
            continue
        label = _label(k)
        if isinstance(v, dict):
            sub = _lines(v, drop, depth + 1, indent + "  ")
            if sub:
                out.append(f"{indent}- {label}:")
                out.extend(sub)
        elif isinstance(v, list):
            if all(not isinstance(x, (dict, list)) for x in v):
                vals = [_scalar(x) for x in v if not _empty(x)]
                if vals:
                    out.append(f"{indent}- {label}: {', '.join(vals)}")
            else:
                out.append(f"{indent}- {label}:")
                for x in v[:MAX_ITEMS]:
                    if isinstance(x, dict):
                        parts = [f"{_label(a)}: {_scalar(b)}" for a, b in x.items()
                                 if not _skip(str(a), drop) and not _empty(b) and not isinstance(b, (dict, list))]
                        if parts:
                            out.append(f"{indent}  - " + "; ".join(parts))
        else:
            out.append(f"{indent}- {label}: {_scalar(v)}")
    return out


def _items(data) -> tuple[list, dict]:
    """(items, header fields): a list, a dict holding a list of objects, or one object."""
    if isinstance(data, list):
        return data, {}
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                return v, {a: b for a, b in data.items() if a != k}
        return [data], {}
    return [], {}


def json_to_markdown(data, title: str = "", item_title: str = "", drop: list[str] | None = None) -> str:
    drop_set = set(drop or [])
    items, header = _items(data)
    out: list[str] = []
    if header:
        out.extend(_lines(header, drop_set, 0, ""))
    for i, it in enumerate(items[:MAX_ITEMS], 1):
        if not isinstance(it, dict):
            if not _empty(it):
                out.append(f"- {_scalar(it)}")
            continue
        key = item_title if item_title and it.get(item_title) else next(
            (k for k in _TITLE_KEYS if isinstance(it.get(k), str) and it.get(k)), "")
        heading = _scalar(it[key]) if key else f"{title or 'Item'} {i}"
        body = _lines({k: v for k, v in it.items() if k != key}, drop_set, 0, "")
        out.append(f"\n## {heading}")
        out.extend(body)
    # Not clean_text(): that collapses the indentation that shows which value belongs to what.
    text = "\n".join(line.rstrip() for line in "\n".join(out).splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def fetch_json(url: str, timeout: float = 15.0, allow_private: bool = False):
    """GET a JSON URL as this bot. Refuses private/localhost hosts (SSRF guard)."""
    from .scraper import _is_public_host

    host = urlparse(url).hostname or ""
    if not allow_private and not _is_public_host(host):
        raise ValueError(f"refusing a private or unresolvable host: {host}")
    r = httpx.get(url, timeout=timeout, follow_redirects=True,
                  headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    r.raise_for_status()
    return r.json()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "data"

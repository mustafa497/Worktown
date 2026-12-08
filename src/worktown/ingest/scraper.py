"""Same-domain website crawler. Respects robots.txt, caps pages and depth,
skips binaries, and saves each page as markdown under clients/<id>/docs/web/.
"""
from __future__ import annotations

import hashlib
import ipaddress
import re
import socket
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from .loaders import clean_text, html_to_markdown

USER_AGENT = "WorktownBot/0.1 (+knowledge-base builder)"
SKIP_EXT = re.compile(r"\.(png|jpe?g|gif|webp|svg|ico|css|js|zip|rar|mp4|mp3|woff2?|ttf|xml|json)$", re.I)
# Pages customers ask about most; crawled before listings and blog posts.
INFO_PAGE = re.compile(
    r"about|contact|faq|help|shipping|delivery|return|refund|exchange|polic|store|location|branch|terms",
    re.I)
# Pages with no knowledge in them that eat the page budget: carts, logins, search results,
# and the same listing re-sorted, filtered or paginated.
LOW_VALUE = re.compile(
    r"/(cart|checkout|checkouts|account|login|register|search|wishlist)(/|$|\?)"
    r"|[?&](q|sort_by|sort|filter[^=]*|page|variant)=", re.I)


@dataclass
class ScrapeEvent:
    kind: str  # "page" | "skip" | "error" | "done"
    url: str
    title: str = ""
    chars: int = 0
    path: str = ""
    reason: str = ""


def _is_public_host(host: str) -> bool:
    """SSRF guard: refuse localhost / private / link-local targets."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


def _norm(url: str) -> str:
    url, _ = urldefrag(url)
    p = urlparse(url)
    path = p.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return f"{p.scheme}://{p.netloc.lower()}{path}" + (f"?{p.query}" if p.query else "")


def _slug(url: str) -> str:
    p = urlparse(url)
    s = re.sub(r"[^a-z0-9]+", "-", (p.path + ("-" + p.query if p.query else "")).lower()).strip("-")
    return (s or "home")[:80] + "-" + hashlib.sha1(url.encode()).hexdigest()[:6]


def _get(client: httpx.Client, url: str, **kw) -> httpx.Response:
    """GET that waits and retries when the site says "too many requests" (429/503),
    honouring Retry-After up to 10 s. Shops rate-limit bots quickly."""
    for attempt in range(3):
        r = client.get(url, **kw)
        if r.status_code not in (429, 503) or attempt == 2:
            return r
        try:
            wait = float(r.headers.get("retry-after", ""))
        except ValueError:
            wait = 2.0 * (attempt + 1)
        time.sleep(min(max(wait, 1.0), 10.0))
    return r


def _money(amount: str | float | None, currency: str) -> str:
    """'1150.00' -> 'PKR 1,150'. Written the way shops print prices, so the grounding check
    (which compares digits with commas removed) matches what the bot will say."""
    try:
        v = float(amount)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return ""
    num = f"{v:,.0f}" if v == int(v) else f"{v:,.2f}"
    return f"{currency} {num}".strip()


def product_markdown(p: dict, origin: str, currency: str) -> tuple[str, str, str]:
    """One store-feed product -> (url, title, markdown): description, then every size/price."""
    title = (p.get("title") or "").strip()
    url = f"{origin}/products/{p.get('handle', '')}"
    lines = [f"Product page: {url}"]
    if p.get("product_type"):
        lines.append(f"Category: {p['product_type']}")
    tags = p.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",")]
    if tags:
        lines.append("Tags: " + ", ".join(t for t in tags if t))
    _, desc = html_to_markdown(f"<body>{p.get('body_html') or ''}</body>")
    if desc.strip():
        lines += ["", "## Description", clean_text(desc)]
    options = p.get("options") or []
    opts = [o.get("name", "") for o in options]
    variants = [v for v in p.get("variants") or [] if _money(v.get("price"), currency)]

    def price_text(v: dict) -> str:
        price = _money(v.get("price"), currency)
        try:  # "on sale" only when the regular price is really higher (stores get this wrong)
            on_sale = float(v.get("compare_at_price") or 0) > float(v.get("price"))
        except (TypeError, ValueError):
            on_sale = False
        return price + (f" (on sale, regular {_money(v.get('compare_at_price'), currency)})" if on_sale else "")

    rows = []
    if len(variants) > 12:
        # Bundles with "pick any 3" options have hundreds of combinations at one price:
        # summarise as one line per price plus the choices, instead of drowning the facts.
        by_price: dict[str, int] = {}
        for v in variants:
            by_price[price_text(v)] = by_price.get(price_text(v), 0) + 1
        rows += [f"- {n} option combinations: {pt}" for pt, n in by_price.items()]
        for o in options:
            vals = [str(x) for x in o.get("values") or []]
            if vals:
                rows.append(f"- {o.get('name', 'Option')} choices: " + ", ".join(dict.fromkeys(vals)))
    else:
        for v in variants:
            name = (v.get("title") or "").strip()
            label = title if name in ("", "Default Title") else (
                f"{opts[0]}: {name}" if len(opts) == 1 and opts[0] and opts[0] != "Title" else name)
            row = f"- {label}: {price_text(v)}"
            if v.get("available") is False:
                row += " (sold out)"
            rows.append(row)
    if rows:
        lines += ["", f"## {title} prices and sizes", *rows]
    return url, title, "\n".join(lines)


def _store_feed(client: httpx.Client, origin: str, status: dict | None = None) -> Iterator[tuple[str, str, str]]:
    """Storefronts that publish a product feed (/products.json, used by Shopify stores) give
    every product's description, sizes and prices in one clean request, far better than
    crawling product pages one by one. Yields nothing for sites without one; `status["code"]`
    records the HTTP status so the caller can say why (e.g. 429 = rate-limited)."""
    status = status if status is not None else {}
    currency = ""
    try:
        cart = _get(client, f"{origin}/cart.js")
        if cart.status_code == 200:  # served as text/javascript by some stores; parse it anyway
            currency = str(cart.json().get("currency") or "")
    except (httpx.HTTPError, ValueError, AttributeError):
        pass
    for page in range(1, 9):  # 250 per page, up to 2,000 products
        try:
            r = _get(client, f"{origin}/products.json", params={"limit": 250, "page": page})
            status.setdefault("code", r.status_code)
            if r.status_code != 200:
                return
            products = r.json().get("products")
        except (httpx.HTTPError, ValueError, AttributeError):
            return
        if not isinstance(products, list) or not products:
            return
        for p in products:
            if isinstance(p, dict) and p.get("title") and p.get("handle"):
                yield product_markdown(p, origin, currency)
        if len(products) < 250:  # last page: don't spend another request (shops rate-limit this)
            return


def jsonld_prices(html: str) -> str:
    """Prices from the schema.org Product / ProductGroup data shops embed for search engines.
    Product pages often fill sizes and prices in with JavaScript, so the page text has one price
    at most; this gives every size, even when the store's product feed is unavailable."""
    import json

    from selectolax.lexbor import LexborHTMLParser as HTMLParser

    blocks: list[str] = []
    for s in HTMLParser(html).css('script[type="application/ld+json"]'):
        try:
            data = json.loads(s.text() or "")
        except ValueError:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for it in items:
            if not isinstance(it, dict) or not re.search(r"Product", str(it.get("@type", ""))):
                continue
            name = str(it.get("name") or "").strip()
            variants = it.get("hasVariant") or [it]
            rows = []
            for v in variants if isinstance(variants, list) else [variants]:
                offers = v.get("offers") if isinstance(v, dict) else None
                for o in offers if isinstance(offers, list) else [offers]:
                    if not isinstance(o, dict) or o.get("price") in (None, ""):
                        continue
                    price = _money(o.get("price"), str(o.get("priceCurrency") or ""))
                    label = str(v.get("name") or o.get("name") or name).strip()
                    row = f"- {label}: {price}"
                    if "OutOfStock" in str(o.get("availability", "")):
                        row += " (sold out)"
                    rows.append(row)
            if rows and len(rows) <= 40:
                blocks.append(f"## {name} prices and sizes\n" + "\n".join(dict.fromkeys(rows)))
    return "\n\n".join(blocks)


def _sitemap_urls(client: httpx.Client, origin: str, robots: RobotFileParser, host: str,
                  limit: int = 400) -> list[str]:
    """Page URLs from sitemap.xml (following one level of sitemap indexes), so pages deep in the
    site are found even when the home page doesn't link to them."""
    roots = list(robots.site_maps() or []) or [f"{origin}/sitemap.xml"]
    out: list[str] = []
    todo, visited = roots[:5], set()
    while todo and len(visited) < 12 and len(out) < limit:
        sm = todo.pop(0)
        if sm in visited:
            continue
        visited.add(sm)
        try:
            r = client.get(sm)
        except httpx.HTTPError:
            continue
        if r.status_code != 200:
            continue
        for loc in re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", r.text):
            loc = loc.replace("&amp;", "&")
            if urlparse(loc).netloc.lower() != host:
                continue
            if re.search(r"sitemap[^/]*\.xml", urlparse(loc).path, re.I):
                todo.append(loc)
            elif not SKIP_EXT.search(urlparse(loc).path):
                out.append(_norm(loc))
    return out[:limit]


def crawl(start_url: str, out_dir: Path, max_pages: int = 30, max_depth: int = 2,
          timeout: float = 15.0, allow_private: bool = False) -> Iterator[ScrapeEvent]:
    if not re.match(r"^https?://", start_url):
        start_url = "https://" + start_url
    start = _norm(start_url)
    host = urlparse(start).netloc
    if not allow_private and not _is_public_host(urlparse(start).hostname or ""):
        yield ScrapeEvent("error", start, reason="refusing to crawl a private or unresolvable host")
        yield ScrapeEvent("done", start)
        return

    robots = RobotFileParser()
    try:
        r = httpx.get(f"{urlparse(start).scheme}://{host}/robots.txt", timeout=timeout,
                      headers={"User-Agent": USER_AGENT}, follow_redirects=True)
        robots.parse(r.text.splitlines() if r.status_code == 200 else [])
    except httpx.HTTPError:
        robots.parse([])

    out_dir.mkdir(parents=True, exist_ok=True)
    origin = f"{urlparse(start).scheme}://{host}"
    seen: set[str] = {start}
    content_hashes: set[str] = set()
    queue: deque[tuple[str, int]] = deque([(start, 0)])
    saved = 0
    with httpx.Client(timeout=timeout, follow_redirects=True,
                      headers={"User-Agent": USER_AGENT}) as client:
        # 1. Product feed: one clean doc per product (doesn't count against max_pages).
        feed, feed_status = 0, {}
        for purl, ptitle, pmd in _store_feed(client, origin, feed_status):
            purl = _norm(purl)
            seen.add(purl)
            path = out_dir / f"{_slug(purl)}.md"
            path.write_text(f"<!-- source: {purl} -->\n# {ptitle}\n\n{pmd}\n", encoding="utf-8")
            feed += 1
            yield ScrapeEvent("page", purl, title=ptitle, chars=len(pmd), path=path.name)
        # The feed lists what is actually for sale. Other /products/ pages (drafts, hidden
        # demos, old sizes still in the sitemap) would teach the bot wrong products and prices.
        skip_products = feed > 0
        if not feed and feed_status.get("code") not in (None, 404):
            yield ScrapeEvent("skip", f"{origin}/products.json",
                              reason=f"product feed unavailable ({feed_status['code']}), crawling product pages instead")

        def wanted(u: str) -> bool:
            return not LOW_VALUE.search(u) and not (skip_products and "/products/" in urlparse(u).path)

        # 2. Sitemap pages go first, shallow paths first, so key pages beat menu links.
        #    Product pages are never taken from the sitemap: sitemaps also list unlisted drafts
        #    and old items. Without a feed, products are reached through on-site links
        #    (collection -> product), i.e. what a customer can actually see, and the sitemap
        #    gets at most half the page budget so those links still get crawled.
        seed_cap = max_pages if skip_products else max(1, max_pages // 2)
        seeds = 0
        ranked = sorted(_sitemap_urls(client, origin, robots, host),
                        key=lambda u: (not INFO_PAGE.search(urlparse(u).path), urlparse(u).path.count("/")))
        for u in ranked:
            if seeds >= seed_cap:
                break
            if u not in seen and wanted(u) and "/products/" not in urlparse(u).path:
                seen.add(u)
                queue.append((u, 1))
                seeds += 1
        first = True
        # Without a feed, product pages may use at most half the budget: a big catalogue
        # (thousands of books) would otherwise crowd out store, FAQ and policy pages.
        product_cap, products_saved = max(1, max_pages // 2), 0
        while queue and saved < max_pages:
            url, depth = queue.popleft()
            is_product = "/products/" in urlparse(url).path
            if is_product and products_saved >= product_cap:
                continue
            if not first:
                time.sleep(0.3)  # be polite: shops rate-limit fast crawlers
            first = False
            if not robots.can_fetch(USER_AGENT, url):
                yield ScrapeEvent("skip", url, reason="blocked by robots.txt")
                continue
            try:
                resp = _get(client, url)
            except httpx.HTTPError as e:
                yield ScrapeEvent("error", url, reason=str(e)[:120])
                continue
            if urlparse(str(resp.url)).netloc != host:
                yield ScrapeEvent("skip", url, reason="redirected off-site")
                continue
            ctype = resp.headers.get("content-type", "")
            if resp.status_code != 200 or "text/html" not in ctype:
                yield ScrapeEvent("skip", url, reason=f"status {resp.status_code} {ctype.split(';')[0]}")
                continue
            html = resp.text
            title, md = html_to_markdown(html)
            prices = jsonld_prices(html)
            md = clean_text(f"{md}\n\n{prices}" if prices else md)
            h = hashlib.sha256(md.encode()).hexdigest()
            if len(md) < 120 or h in content_hashes:
                yield ScrapeEvent("skip", url, reason="thin or duplicate page")
            else:
                content_hashes.add(h)
                path = out_dir / f"{_slug(url)}.md"
                body = f"<!-- source: {url} -->\n# {title or url}\n\n{md}\n"
                path.write_text(body, encoding="utf-8")
                saved += 1
                products_saved += is_product
                yield ScrapeEvent("page", url, title=title, chars=len(md), path=path.name)
            if depth < max_depth:
                from selectolax.lexbor import LexborHTMLParser as HTMLParser

                for a in HTMLParser(html).css("a[href]"):
                    href = a.attributes.get("href") or ""
                    if href.startswith(("mailto:", "tel:", "javascript:", "#")):
                        continue
                    nxt = _norm(urljoin(url, href))
                    if urlparse(nxt).netloc != host or SKIP_EXT.search(urlparse(nxt).path) or not wanted(nxt):
                        continue
                    if nxt not in seen:
                        seen.add(nxt)
                        if INFO_PAGE.search(urlparse(nxt).path) or (
                                not skip_products and "/products/" in urlparse(nxt).path):
                            # policies/FAQ/stores (often only linked from the footer) and, with no
                            # feed, products are the knowledge: fetch them before more listings
                            queue.appendleft((nxt, depth + 1))
                        else:
                            queue.append((nxt, depth + 1))
    yield ScrapeEvent("done", start, chars=saved)

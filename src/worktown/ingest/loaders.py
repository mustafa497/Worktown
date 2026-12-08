"""File loaders -> Document. Text is normalised to light markdown (# headings kept)."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from ..interfaces import Document

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm", ".csv"}


class UnreadableDocument(Exception):
    pass


# Template filler left on live sites ("Lorem ipsum dolor sit amet..." under a coach's photo).
# It is never company information, and a bot quoting it looks broken.
_PLACEHOLDER = re.compile(r"(?im)^.*\blorem ipsum dolor sit amet\b.*$\n?")


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = _PLACEHOLDER.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, p in enumerate(reader.pages, 1):
        t = p.extract_text() or ""
        if t.strip():
            pages.append(f"# Page {i}\n{t}")
    return "\n\n".join(pages)


def _docx(data: bytes) -> str:
    import docx

    d = docx.Document(io.BytesIO(data))
    out = []
    for para in d.paragraphs:
        t = para.text.strip()
        if not t:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            level = re.sub(r"\D", "", style) or "1"
            out.append("#" * min(int(level), 4) + " " + t)
        else:
            out.append(t)
    for table in d.tables:
        for row in table.rows:
            out.append(" | ".join(c.text.strip() for c in row.cells))
    return "\n\n".join(out)


# Class/id of review and testimonial widgets (incl. common review apps). "preview" must not match.
_WIDGET = re.compile(r"(?<![a-z])(reviews?|testimonials?)|jdgm|judgeme|yotpo|stamped-|loox|okendo", re.I)

_TESTIMONIAL_HEADING = re.compile(
    r"^\s*(customer |client )?(reviews?|testimonials?)\s*$|what (our )?(customers|clients|people) (say|are saying)"
    r"|hear from our|from our (fans|customers|clients)|loved by", re.I)

_PRICE_BLOCK = re.compile(
    r"Regular price (?P<reg>.+?) Regular price (?P<cmp>.*?) ?Sale price (?P<sale>.+?)"
    r"(?= Unit price| Choose options| Add to cart| Sold out| Sale\b|$)")


def _tidy(t: str) -> str:
    """Strip storefront widget text that buries the facts in a scraped line."""
    # "Regular price Rs.750 Regular price Sale price Rs.550 ..." -> "Price Rs.550 (regular Rs.750)"
    def price(m: re.Match) -> str:
        sale, cmp_ = m.group("sale").strip(), m.group("cmp").strip()
        reg = m.group("reg").strip()
        was = cmp_ or (reg if reg != sale else "")
        return f"Price {sale}" + (f" (regular {was})" if was and was != sale else "")
    t = _PRICE_BLOCK.sub(price, t)
    t = re.sub(r"\b(\d(?:\.\d)?) / 5\.0 \((\d+)\) \2 total reviews?", r"rated \1/5 (\2 reviews)", t)
    t = re.sub(r"\s*\b(Unit price / per|Choose options|Add to cart|Quick view)\b\s*", " ", t)
    # "Almond Chia Granola Sale Almond Chia Granola rated..." -> name once
    t = re.sub(r"^(.{3,80}?) (?:Sale |Sold out )?\1\b", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def html_to_markdown(html: str) -> tuple[str, str]:
    """Main-text extraction: drop chrome, keep headings, paragraphs, list items, tables."""
    from selectolax.lexbor import LexborHTMLParser as HTMLParser

    tree = HTMLParser(html)
    tnode = tree.css_first("title")
    title = tnode.text(strip=True) if tnode else ""
    for sel in ("script", "style", "noscript", "svg", "nav", "footer", "header", "form", "iframe"):
        for n in tree.css(sel):
            n.decompose()
    # Review / testimonial widgets: customer opinions, not company facts, and their volume
    # outranks the real answer in retrieval. Outermost matches only (children go with them).
    hits = [n for n in tree.css("[class], [id]") if _WIDGET.search(
        f"{n.attributes.get('class') or ''} {n.attributes.get('id') or ''}")]
    ids = {n.mem_id for n in hits}

    def nested(n) -> bool:
        a = n.parent
        while a is not None:
            if a.mem_id in ids:
                return True
            a = a.parent
        return False

    # Theme testimonial blocks have no tell-tale class: recognise them by their heading and drop
    # the enclosing <section> (whole sections only, so ordinary text is never removed).
    for h in tree.css("h1, h2, h3, h4"):
        if _TESTIMONIAL_HEADING.search(h.text(strip=True) or ""):
            a = h.parent
            while a is not None and a.tag != "section":
                a = a.parent
            if a is not None and a.mem_id not in ids:
                hits.append(a)
                ids.add(a.mem_id)

    for n in [n for n in hits if not nested(n)]:  # decide everything before removing anything
        n.decompose()
    root = tree.css_first("main") or tree.css_first("article") or tree.body or tree.root
    if root is None:
        return title, ""
    lines: list[str] = []
    emitted: set[int] = set()
    for n in root.css("h1, h2, h3, h4, p, li, tr, td, th, dt, dd, blockquote, pre"):
        # Text inside an element already written out (a product card <li> holding its own <h3>
        # and price) is part of that line: writing it again would repeat it 2-3 times.
        a, inside = n.parent, False
        while a is not None:
            if a.mem_id in emitted:
                inside = True
                break
            a = a.parent
        if inside:
            continue
        if n.tag == "tr":  # one line per table row, so each value stays next to its label
            cells = [re.sub(r"\s+", " ", c.text(separator=" ", strip=True)) for c in n.css("th, td")]
            t = " | ".join(c for c in cells if c)
        else:
            t = _tidy(re.sub(r"\s+", " ", n.text(separator=" ", strip=True)))
        if not t or len(t) < 2:
            continue
        emitted.add(n.mem_id)
        tag = n.tag
        if tag in ("h1", "h2", "h3", "h4"):
            lines.append("#" * int(tag[1]) + " " + t)
        elif tag == "li":
            lines.append("- " + t)
        else:
            lines.append(t)
    seen, uniq = set(), []
    for line in lines:  # nested elements produce repeats
        if line not in seen:
            seen.add(line)
            uniq.append(line)
    return title, "\n\n".join(uniq)


def _csv(data: bytes) -> str:
    text = data.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return ""
    header = rows[0]
    # One paragraph per row, "col: value" pairs, so each row is retrievable on its own.
    return "\n\n".join(
        "; ".join(f"{h.strip()}: {v.strip()}" for h, v in zip(header, r) if v.strip()) for r in rows[1:]
    )


def load_bytes(name: str, data: bytes, source: str | None = None) -> Document:
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise UnreadableDocument(f"unsupported file type: {ext or name}")
    title = Path(name).stem.replace("_", " ").replace("-", " ").strip()
    try:
        if ext == ".pdf":
            text, kind = _pdf(data), "pdf"
        elif ext == ".docx":
            text, kind = _docx(data), "docx"
        elif ext in (".html", ".htm"):
            t, text = html_to_markdown(data.decode("utf-8", errors="replace"))
            title, kind = t or title, "html"
        elif ext == ".csv":
            text, kind = _csv(data), "csv"
        else:
            text, kind = data.decode("utf-8", errors="replace"), ("txt" if ext == ".txt" else "md")
    except Exception as e:  # corrupt / encrypted files
        raise UnreadableDocument(f"{name}: {e}") from e
    text = clean_text(text)
    if len(text) < 20:
        raise UnreadableDocument(f"{name}: no extractable text (scanned PDF or empty file?)")
    return Document(source=source or name, title=title, text=text, kind=kind)


def load_path(path: Path, base: Path) -> Document:
    rel = path.relative_to(base).as_posix()
    data = path.read_bytes()
    if path.suffix.lower() == ".md" and data.startswith(b"<!-- source:"):
        # Scraped page: keep the original URL as the source.
        first, _, rest = data.decode("utf-8", errors="replace").partition("\n")
        # strip() first: files saved on Windows end the line with "\r", which hid the "-->".
        url = first.strip().removeprefix("<!-- source:").removesuffix("-->").strip()
        doc = load_bytes(path.name, rest.encode("utf-8"), source=url)
        m = re.match(r"#\s+(.+)", doc.text)
        doc.title = m.group(1).strip() if m else url
        doc.kind = "web"
        return doc
    return load_bytes(path.name, data, source=rel)

"""File loaders -> Document. Text is normalised to light markdown (# headings kept)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import logging
import re
from functools import lru_cache
from pathlib import Path

from ..interfaces import Document

log = logging.getLogger(__name__)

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


# ---- tables ------------------------------------------------------------------------------
# A table read as plain text loses which value belongs to which column ("Weekend 3 months
# 5,000"). Every table, whatever the format, becomes one self-contained line per row with the
# header names repeated: "Plan: Weekend; Duration: 3 months; Fee: Rs 5,000". The same "; "
# format as CSV rows, so chunker.is_row_line recognises all of them.

def _cell(c) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\*\*|__", "", str(c if c is not None else ""))).strip()


def table_lines(rows: list[list], caption: str = "") -> list[str]:
    """Rows (first row = header) -> one line per data row, each naming its columns. A one-column
    or one-row table has no headers to repeat: its cells are returned as plain lines."""
    rows = [[_cell(c) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    if len(rows) < 2 or width < 2:
        return [" ".join(c for c in r if c) for r in rows]
    header = rows[0] + [""] * (width - len(rows[0]))
    header = [h or f"Column {i + 1}" for i, h in enumerate(header)]
    lead = f"{caption.strip()} - " if caption.strip() else ""
    out = []
    for r in rows[1:]:
        if r == rows[0]:  # header repeated at the top of the next page
            continue
        pairs = [f"{h}: {v}" for h, v in zip(header, r) if v]
        if pairs:
            out.append(lead + "; ".join(pairs))
    return out


_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def md_tables_to_rows(text: str) -> str:
    """Markdown pipe tables -> one paragraph per row (table_lines)."""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and "|" in lines[i] and _MD_TABLE_SEP.match(lines[i + 1]):
            rows = [lines[i].strip().strip("|").split("|")]
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                rows.append(lines[j].strip().strip("|").split("|"))
                j += 1
            out.append("\n\n" + "\n\n".join(table_lines(rows)) + "\n")
            i = j
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


# ---- PDF ---------------------------------------------------------------------------------

def _pdf_plain(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, p in enumerate(reader.pages, 1):
        t = p.extract_text() or ""
        if t.strip():
            pages.append(f"# Page {i}\n{t}")
    return "\n\n".join(pages)


def _pdf_plumber(data: bytes) -> str:
    """Tables found by ruling lines and text alignment (no ML model). Page text outside the
    tables is kept as is; each table follows as row lines."""
    import pdfplumber

    pages = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for i, page in enumerate(pdf.pages, 1):
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]

            def outside(obj, boxes=boxes) -> bool:
                if obj.get("object_type") != "char":
                    return True
                x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
                return not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)

            text = (page.filter(outside) if boxes else page).extract_text() or ""
            parts = [text.strip()] if text.strip() else []
            for t in tables:
                lines = table_lines(t.extract())
                if lines:
                    parts.append("\n\n".join(lines))
            if parts:
                pages.append(f"# Page {i}\n" + "\n\n".join(parts))
    return "\n\n".join(pages)


def _label(item) -> str:
    lab = getattr(item, "label", "")
    return str(getattr(lab, "value", lab)).split(".")[-1].lower()


def docling_to_markdown(document) -> str:
    """A Docling document -> the engine's light markdown: headings stay headings (so
    chunker._sections works unchanged), tables become row lines labelled with their caption."""
    out: list[str] = []
    captions: set[str] = set()
    items = [it for it, _ in document.iterate_items()]
    for it in items:
        if _label(it) == "table" and hasattr(it, "caption_text"):
            captions.add((it.caption_text(document) or "").strip())
    for it in items:
        label = _label(it)
        text = _cell(getattr(it, "text", ""))
        if label in ("page_header", "page_footer", "picture"):
            continue
        if label == "table":
            grid = getattr(getattr(it, "data", None), "grid", None) or []
            rows = [[getattr(c, "text", "") for c in row] for row in grid]
            cap = it.caption_text(document) if hasattr(it, "caption_text") else ""
            lines = table_lines(rows, cap or "")
            if lines:
                out.append("\n\n".join(lines))
        elif not text or (label == "caption" and text in captions):
            continue
        elif label == "title":
            out.append(f"# {text}")
        elif label == "section_header":
            out.append("#" * min(int(getattr(it, "level", 1) or 1) + 1, 4) + f" {text}")
        elif label == "list_item":
            out.append(f"- {text}")
        else:
            out.append(text)
    return "\n\n".join(out)


@lru_cache(maxsize=1)
def _docling_converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


def _pdf_docling(data: bytes) -> str:
    from docling.datamodel.base_models import DocumentStream

    res = _docling_converter().convert(DocumentStream(name="upload.pdf", stream=io.BytesIO(data)))
    return docling_to_markdown(res.document)


def layout_backends() -> list[tuple[str, object]]:
    """Layout parsers that are installed, best first. Docling is an optional extra
    (`uv sync --extra layout`): it reads layout with ML models, far better on scanned or
    complex PDFs, but pulls in torch. pdfplumber is always there."""
    out: list[tuple[str, object]] = []
    if importlib.util.find_spec("docling") is not None:
        out.append(("docling", _pdf_docling))
    if importlib.util.find_spec("pdfplumber") is not None:
        out.append(("pdfplumber", _pdf_plumber))
    return out


def _cache_path(name: str, data: bytes) -> Path:
    from .. import config as C

    key = hashlib.sha256(name.encode() + b"\x00" + data).hexdigest()[:32]
    return C.DATA_DIR / "parse-cache" / f"{key}.md"


def _pdf(data: bytes, parser: str = "layout") -> str:
    """Layout parsers first (cached by file content: a rebuild doesn't re-parse an unchanged
    PDF); any failure falls back to the next one and finally to plain text. Never drops a doc."""
    if parser == "layout":
        for name, fn in layout_backends():
            path = _cache_path(name, data)
            if path.exists():
                return path.read_text(encoding="utf-8")
            try:
                text = fn(data)
            except Exception as e:  # noqa: BLE001 - a broken parser must not lose the document
                log.warning("PDF layout parser %s failed (%s); trying the next one", name, e)
                continue
            if text.strip():
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text, encoding="utf-8")
                except OSError:
                    pass
                return text
        log.warning("no PDF layout parser worked; reading the PDF as plain text")
    return _pdf_plain(data)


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
        out.extend(table_lines([[c.text for c in row.cells] for row in table.rows]))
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
    for n in root.css("h1, h2, h3, h4, table, p, li, tr, td, th, dt, dd, blockquote, pre"):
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
        if n.tag == "table":
            # A data table (rows of cells, no nested headings or tables: those are layout
            # tables) -> one line per row naming its columns. Layout tables fall through to
            # their rows and cells below.
            trs = n.css("tr")
            rows = [[c.text(separator=" ", strip=True) for c in tr.css("th, td")] for tr in trs]
            if (len(rows) >= 2 and max(map(len, rows)) >= 2
                    and n.css_first("table table, h1, h2, h3, h4, ul, ol") is None):
                cap = n.css_first("caption")
                emitted.add(n.mem_id)
                lines.extend(table_lines(rows, cap.text(strip=True) if cap else ""))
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


def load_bytes(name: str, data: bytes, source: str | None = None, pdf_parser: str = "layout") -> Document:
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise UnreadableDocument(f"unsupported file type: {ext or name}")
    title = Path(name).stem.replace("_", " ").replace("-", " ").strip()
    try:
        if ext == ".pdf":
            text, kind = _pdf(data, pdf_parser), "pdf"
        elif ext == ".docx":
            text, kind = _docx(data), "docx"
        elif ext in (".html", ".htm"):
            t, text = html_to_markdown(data.decode("utf-8", errors="replace"))
            title, kind = t or title, "html"
        elif ext == ".csv":
            text, kind = _csv(data), "csv"
        else:
            text = md_tables_to_rows(data.decode("utf-8", errors="replace"))
            kind = "txt" if ext == ".txt" else "md"
    except Exception as e:  # corrupt / encrypted files
        raise UnreadableDocument(f"{name}: {e}") from e
    text = clean_text(text)
    if len(text) < 20:
        raise UnreadableDocument(f"{name}: no extractable text (scanned PDF or empty file?)")
    return Document(source=source or name, title=title, text=text, kind=kind)


def load_path(path: Path, base: Path, pdf_parser: str = "layout") -> Document:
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
    return load_bytes(path.name, data, source=rel, pdf_parser=pdf_parser)

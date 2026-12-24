"""File loaders -> Document. Text is normalised to light markdown (# headings kept)."""
from __future__ import annotations

import csv
import functools
import hashlib
import importlib.util
import io
import json
import logging
import os
import re
import threading
import uuid
from itertools import takewhile
from pathlib import Path

from ..interfaces import Document

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".md", ".markdown", ".txt", ".html", ".htm", ".csv"}
PDF_PARSERS = ("layout", "plain")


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


# --- Tables -------------------------------------------------------------------------------
# A table flattened to text loses which header a value belongs to ("PKR 5,000" ends up far
# from "Fee"). Every row becomes one self-contained sentence instead, labelled with the
# table's heading and caption and naming each value's column:
#   "Price list > Weekend Programme: Plan: Weekend, Duration: 3 months, Fee: PKR 5,000"

def _cell(v) -> str:
    return re.sub(r"\s+", " ", str(v if v is not None else "")).strip()


def table_label(*parts: str) -> str:
    """Nearest heading and caption, outermost first, without repeats."""
    out: list[str] = []
    for p in parts:
        p = _cell(p).rstrip(":")
        if p and p.casefold() not in (o.casefold() for o in out):
            out.append(p)
    return " > ".join(out)


def _title_like(text: str) -> bool:
    """A short line that reads as a title ("Price list", "Fees:"), not a sentence."""
    t = _cell(text)
    return 0 < len(t) <= 60 and len(t.split()) <= 8 and not t.endswith((".", "!", "?")) \
        and not t.startswith(("- ", "#"))


def nearest_heading(heading: str, line_above: str) -> str:
    """The heading a table belongs to. A title-like line directly above the table is added to
    it: Docling labels a lone "Price list" line as plain text, and Word documents and web pages
    often use a bold paragraph instead of a heading ("Academy > Fees")."""
    return table_label(heading, line_above) if _title_like(line_above) else heading


# A value, not a name: a price ("PKR 5,000", "Rs.550", "5,000 PKR", "550/-"), a bare number or
# time ("320", "12:30", "10 am"). Years ("2026") are column names in fee tables.
_PRICE = re.compile(r"(?i)(?:\b(?:rs|pkr|usd|aed|sar|inr)\.?|[$€£₨])\s*\d"
                    r"|\d\s*(?:rs|pkr|usd|aed|sar|inr)\b|\d\s*/-")
_NUMERIC = re.compile(r"(?i)^[\d\s,.:/%+\-–()]*\d[\d\s,.:/%+\-–()]*(?:am|pm)?$")
_YEAR = re.compile(r"^(?:19|20)\d\d$")


def _label_like(text: str) -> bool:
    """Reads as a column or row name ("Fee", "Ages 5-8", "2026"), not a value."""
    t = _cell(text)
    if not t or len(t) > 40 or _PRICE.search(t):
        return False
    return bool(_YEAR.match(t)) or not _NUMERIC.match(t)


def _guess_header_rows(rows: list[list[str]]) -> int:
    """No header marked by the source (no <th>, a Word table with a plain first row): the first
    row is the header when it holds 2+ different cells that all read as names. 0 means no
    header (a grid of product cards, a layout table): a wrong header is worse than none."""
    first = [c for c in rows[0] if c]
    if len(rows) < 2 or len(first) < 2 or len(set(first)) < len(first):
        return 0
    return 1 if all(_label_like(c) for c in first) else 0


def table_names(head_rows: list[list[str]], width: int) -> list[str]:
    """Column names from the header rows; stacked headers are joined ("Fees Monthly"). A column
    with no name gets "" (its values are written bare, never under an invented name)."""
    names = []
    for i in range(width):
        parts: list[str] = []
        for h in head_rows:
            t = h[i] if i < len(h) else ""
            if t and t not in parts:
                parts.append(t)
        names.append(" ".join(parts))
    return names


def _table(grid: list[list], header_rows: int, label: str = "", names: list[str] | None = None,
           section: str = "") -> tuple[list[str], list[str] | None, str]:
    """(lines, column names or None, sub-heading in force at the end). See table_sentences;
    a table continued from the page before also gets that page's sub-heading (`section`)."""
    raw = [[_cell(c) for c in r] for r in grid]
    header_rows = sum(1 for r in raw[:max(header_rows, 0)] if any(r))  # an empty header row is no header
    rows = [r for r in raw if any(r)]
    if not rows:
        return [], names, section
    width = max(len(r) for r in rows)
    mode = "named"
    if names is None:
        # Rows of one cell across the table at the top are its title: they label every row.
        while len(rows) > 1 and width > 1 and len(rows[0]) == 1:
            label = table_label(label, rows.pop(0)[0])
            header_rows = max(header_rows - 1, 0)
        # Below that, a one-cell row ends the header: it is a sub-heading over the rows below
        # (both are <th> rows in HTML, so the source counts it as a header row).
        header_rows = next((i for i, r in enumerate(rows[:header_rows]) if len(r) == 1 and width > 1),
                           header_rows)
        if header_rows >= len(rows):  # every row marked as a header: a misdetection
            header_rows = 0
        if header_rows == 0:
            if width == 2 and all(len(r) == 1 or _label_like(r[0]) for r in rows):
                mode = "pairs"  # name/value rows: "Pages: 320"
            elif not (header_rows := _guess_header_rows(rows)):
                mode = "plain"  # nothing names the values: each row as shown
        if mode == "named":
            names = table_names(rows[:header_rows], width)
            last_head, body = rows[header_rows - 1], rows[header_rows:]
        else:
            names, last_head, body = None, None, rows
    else:  # continues a table whose header row is on the page before
        names = list(names) + [""] * (width - len(names))
        last_head, body = names, rows
    out, used = [], True
    for r in body:
        if mode == "plain":
            out.append(" | ".join(c for c in r if c))
            continue
        if width > 1 and len(r) == 1:  # one cell across the table: a sub-heading for the rows below
            if not used:  # the one before had no rows under it: a note ("* Fees include ..."), kept
                out.append(f"{label}: {section}" if label else section)
            section, used = r[0], False
            continue
        if last_head and [c.casefold() for c in r] == [c.casefold() for c in last_head]:
            continue  # the header row repeated on a new page
        if mode == "pairs":
            text = f"{r[0]}: {r[1]}" if r[0] and r[1] else r[0] or r[1]
        else:
            text = ", ".join(f"{names[i]}: {c}" if names[i] else c for i, c in enumerate(r) if c)
        pre = table_label(label, section)
        out.append(f"{pre}: {text}" if pre else text)
        used = True
    if not used:
        out.append(f"{label}: {section}" if label else section)
    if not out and mode == "named":  # a header with no rows under it
        heads = ", ".join(n for n in names if n)
        out = [f"{label}: {heads}" if label else heads]
    return out, names, section


def table_sentences(grid: list[list], header_rows: int, label: str = "",
                    names: list[str] | None = None) -> list[str]:
    """One sentence per body row, every value named by its column header, prefixed by the
    table's label (and by a sub-heading row, if any):
      "Price list > Weekend Programme: Plan: Weekend, Duration: 3 months, Fee: PKR 5,000"
    grid: rows of cell texts. A row given as ONE cell in a wider table is a cell spanning the
    table: at the top it is the table's title, further down a sub-heading for the rows below.
    The sources (HTML colspan, Word merged cells, Docling spans) pass such rows that way.
    header_rows: leading rows the source marks as column names (<thead>/<th>, Word's header
    row, Docling). With none marked: a 2-column table whose first column reads as names gives
    "name: value" rows, a first row of 2+ names is the header (_guess_header_rows), and
    anything else comes back one line per row as shown, since an invented header puts values
    under the wrong name. names: the header of the page before, for a table continued on the
    next page without its header row."""
    return _table(grid, header_rows, label, names)[0]


_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
_PIPE_SEP = re.compile(r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?$")


def _pipe_cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") and not s.endswith("\\|") else s
    return [c.replace("\\|", "|").strip() for c in re.split(r"(?<!\\)\|", s)]


def pipe_tables_to_rows(md: str) -> str:
    """Markdown pipe tables (header row + |---| line) -> one paragraph per row, labelled with
    the nearest heading above the table. Text that is not such a table is left as it is."""
    lines = md.split("\n")
    out: list[str] = []
    heading, above, i = "", "", 0  # above: the last text line, if nothing came after it
    while i < len(lines):
        line = lines[i]
        m = _MD_HEADING.match(line.strip())
        # A table needs a |---| line with one cell per header (GFM); a lone "---" under a line
        # that happens to hold a "|" is a heading underline or a rule, not a table.
        if ("|" in line and i + 1 < len(lines) and _PIPE_SEP.match(lines[i + 1].strip())
                and len(_pipe_cells(lines[i + 1])) == len(_pipe_cells(line))):
            grid = [_pipe_cells(line)]
            j = i + 2
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                grid.append(_pipe_cells(lines[j]))
                j += 1
            label = table_label(nearest_heading(heading, above))
            out.append("\n\n".join(table_sentences(grid, 1, label)))
            above, i = "", j
            continue
        if m:
            heading, above = m.group(1), ""
        elif line.strip():
            above = line.strip()
        out.append(line)
        i += 1
    return "\n".join(out)


# --- PDF ----------------------------------------------------------------------------------

def _pdf(data: bytes) -> str:
    """Plain text extraction (pypdf): fast and light, but tables lose their structure."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, p in enumerate(reader.pages, 1):
        t = p.extract_text() or ""
        if t.strip():
            pages.append(f"# Page {i}\n{t}")
    return "\n\n".join(pages)


def docling_available() -> bool:
    return importlib.util.find_spec("docling") is not None


def resolve_pdf_parser(choice: str | None) -> str:
    """client.yaml `pdf_parser`; unset means layout when Docling is installed, else plain."""
    if choice in PDF_PARSERS:
        return choice
    return "layout" if docling_available() else "plain"


_converter = None
# One conversion at a time: two Builds at once would otherwise each load the models
# (~1.2 GB peak measured) and share a converter that is not documented as thread-safe.
_converter_lock = threading.Lock()
# Part of the parse cache key: change it when the pipeline options below change.
_DOCLING_OPTIONS = "ocr0-tables1"


def _docling_document(data: bytes):
    """Docling (MIT): a layout model finds headings, lists and tables, and TableFormer
    recovers each table's rows and columns. OCR is off (memory); scanned PDFs still fail."""
    global _converter
    from docling.datamodel.base_models import DocumentStream, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    with _converter_lock:
        if _converter is None:
            opts = PdfPipelineOptions()
            opts.do_ocr = False
            opts.do_table_structure = True
            _converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        return _converter.convert(DocumentStream(name="document.pdf", stream=io.BytesIO(data))).document


def release_layout_model() -> None:
    """Drop Docling's models (~1.2 GB) after a Build, so they do not stay resident in the API
    process that also answers customers. The next Build that meets a new PDF loads them again."""
    global _converter
    with _converter_lock:
        if _converter is None:
            return
        _converter = None
    import gc

    gc.collect()


def _label(item) -> str:
    lab = getattr(item, "label", "")
    return str(getattr(lab, "value", lab))


def _page(item, last: bool = False) -> int | None:
    prov = getattr(item, "prov", None) or []
    return getattr(prov[-1 if last else 0], "page_no", None) if prov else None


def _all_layers():
    """Body and furniture (page headers/footers): Docling's default leaves furniture out."""
    try:
        from docling_core.types.doc import ContentLayer
    except ImportError:  # duck-typed documents (tests) take no filter
        return None
    return {ContentLayer.BODY, ContentLayer.FURNITURE}


# "Page 3", "page 3 of 10", "3 / 10" at the end of a running header or footer.
_PAGE_NO = re.compile(r"(?i)[\s\-–|·,]*(?:\bpage\s*\d+(?:\s*(?:of|/)\s*\d+)?|\b\d{1,4}\s*(?:of|/)\s*\d{1,4})\s*$")


def docling_to_markdown(doc) -> str:
    """Docling's document -> the engine's light markdown: title and section headers become
    # headings (so chunker._sections works unchanged), list items "- ", each table row one
    sentence labelled by the nearest heading and the caption. Running page headers/footers
    (a flyer's phone number, the company line) are kept once, at the top, without page
    numbers. A table continued on the next page without its header row reuses the header."""
    layers = _all_layers()
    items = [it for it, _ in (doc.iterate_items(included_content_layers=layers) if layers
                              else doc.iterate_items())]
    captions = {getattr(c, "cref", None) for it in items if _label(it) == "table"
                for c in (getattr(it, "captions", None) or [])}
    furniture: list[str] = []
    lines: list[str] = []
    heading, above = "", ""  # above: the text item directly before, if it was plain text
    prev = None  # (width, names, label, last page, sub-heading) of a table directly before
    for it in items:
        lab = _label(it)
        if lab in ("page_header", "page_footer") or _label_of(getattr(it, "content_layer", "")) == "furniture":
            t = _PAGE_NO.sub("", _cell(getattr(it, "text", ""))).strip(" -–|·,")
            if t and not t.isdigit() and t not in furniture:
                furniture.append(t)
            continue
        if lab == "picture" or getattr(it, "self_ref", None) in captions:
            continue
        if lab == "table":
            caption = it.caption_text(doc) if hasattr(it, "caption_text") else ""
            cells = it.data.grid
            grid = [_docling_row(row) for row in cells]
            header_rows = 0
            for row in cells:
                if row and all(getattr(c, "column_header", False) for c in row):
                    header_rows += 1
                else:
                    break
            width = max((len(r) for r in cells), default=0)
            page, prev_page = _page(it), prev[3] if prev else None
            if (header_rows == 0 and prev and prev[0] == width and prev[1]
                    and (page is None or prev_page is None or page > prev_page)):
                label = prev[2]  # continued from the page before: its header and sub-heading
                rows, names, section = _table(grid, 0, label, names=prev[1], section=prev[4])
            else:
                label = table_label(nearest_heading(heading, above), caption)
                rows, names, section = _table(grid, header_rows, label)
            lines.extend(rows)
            prev = (width, names, label, _page(it, last=True), section)
            above = ""
            continue
        text = _cell(getattr(it, "text", ""))
        if not text:
            continue
        above, prev = "", None
        if lab == "title":
            lines.append(f"# {text}")
            heading = text
        elif lab == "section_header":
            level = min(int(getattr(it, "level", 1) or 1) + 1, 4)
            lines.append("#" * level + " " + text)
            heading = text
        elif lab == "list_item":
            lines.append(f"- {text}")
        else:
            lines.append(text)
            above = text
    return "\n\n".join(furniture + lines)


def _label_of(value) -> str:
    return str(getattr(value, "value", value) or "")


def _docling_row(row) -> list[str]:
    """Cell texts. Docling puts a spanning cell at every position it covers: a row that is one
    cell across the table, or that Docling marks as a section row, comes back as one cell."""
    texts = [getattr(c, "text", "") or "" for c in row]
    if len(row) > 1 and (len({id(c) for c in row}) == 1
                         or any(getattr(c, "row_section", False) for c in row)):
        return [next((t for t in texts if t.strip()), "")]
    return texts


# This module's source: converted text is cached per version of the conversion code, so a
# change here re-converts cached PDFs from Docling's saved output (seconds, no model).
_CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


@functools.lru_cache(maxsize=1)
def _docling_versions() -> str:
    from importlib.metadata import PackageNotFoundError, version

    out = []
    for pkg in ("docling", "docling-core", "docling-ibm-models", "docling-parse"):
        try:
            out.append(version(pkg))
        except PackageNotFoundError:
            out.append("0")
    return "-".join(out)


def _parse_cache(data: bytes) -> tuple[Path, Path]:
    """(Docling's output as JSON, our converted text). The JSON is keyed by the file's bytes,
    the Docling package versions and pipeline options: the model re-runs only when one of
    those changes. The text is keyed by the JSON key and this module's source (_CODE)."""
    from .. import config

    key = hashlib.sha256(f"{hashlib.sha256(data).hexdigest()}\x00{_docling_versions()}\x00"
                         f"{_DOCLING_OPTIONS}".encode()).hexdigest()[:40]
    folder = config.DATA_DIR / "parsed"
    return folder / f"{key}.docling.json", folder / f"{key}.{_CODE}.md"


def parse_cache_stamp() -> str:
    """Changes whenever converted text is added to the parse cache, so callers holding loaded
    text in memory (cag) know to reload after a Build. A token file, not the folder's mtime:
    file times can tick in ~15 ms steps on Windows, too coarse to tell two writes apart."""
    from .. import config

    try:
        return (config.DATA_DIR / "parsed" / "stamp").read_text(encoding="utf-8")
    except OSError:
        return ""


def _write_atomic(path: Path, text: str) -> None:
    """Readers see no file or the whole file, never part of one: a customer turn reading the
    cache mid-write would otherwise keep truncated text in cag's memory."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:  # read-only disk: still works, just slower next time
        log.warning("parse cache not written: %s", e)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _saved_docling(path: Path):
    """Docling's saved output for a PDF, or None (not saved yet, or unreadable)."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    from docling_core.types.doc import DoclingDocument

    try:
        return DoclingDocument.model_validate_json(raw)
    except ValueError as e:  # a damaged file: parse the PDF again
        log.warning("parse cache %s unreadable (%s); parsing again", path.name, e)
        return None


def _pdf_layout(data: bytes, parse: bool = True) -> str | None:
    """Layout text for a PDF, through the parse cache (see _parse_cache). parse=False (the chat
    path) reads converted text only and returns None if no Build has written it: a customer turn
    never runs the model or loads Docling's libraries."""
    json_path, text_path = _parse_cache(data)
    try:
        return text_path.read_text(encoding="utf-8")
    except OSError:
        if not parse:
            return None
    doc = _saved_docling(json_path)
    if doc is None:
        doc = _docling_document(data)
        _write_atomic(json_path, json.dumps(doc.export_to_dict(), ensure_ascii=False))
    text = docling_to_markdown(doc)
    _write_atomic(text_path, text)
    _write_atomic(text_path.with_name("stamp"), uuid.uuid4().hex)  # see parse_cache_stamp
    return text


def _pdf_text(name: str, data: bytes, choice: str | None, parse: bool = True) -> tuple[str, list[str]]:
    """(text, warnings). The layout path falls back to plain text, never drops the document.
    parse=False (chat path): layout text only if a Build already parsed this file."""
    if resolve_pdf_parser(choice) == "plain":
        return _pdf(data), []
    if not docling_available():
        w = f"{name}: layout PDF parsing needs Docling (uv sync --extra layout); read as plain text"
    else:
        try:
            text = _pdf_layout(data, parse=parse)
            if text is None:  # not built yet: plain text until the next Build parses it
                return _pdf(data), []
            if len(clean_text(text)) >= 20:
                return text, []
            w = f"{name}: layout parser found no text; read as plain text"
        except Exception as e:  # noqa: BLE001 - any Docling failure falls back
            w = f"{name}: layout parser failed ({type(e).__name__}: {e}); read as plain text"[:300]
    log.warning(w)
    return _pdf(data), [w]


# --- DOCX ---------------------------------------------------------------------------------

def _docx_grid(table) -> list[list[str]]:
    """Cell texts per row. python-docx repeats a merged cell in every column it covers and
    carries a vertically merged one down, so each value stays under its own header; a row that
    is one cell across the table (a title or sub-heading) comes back as one cell."""
    grid = []
    for row in table.rows:
        cells = row.cells
        if len(cells) > 1 and len({id(c._tc) for c in cells}) == 1:
            grid.append([cells[0].text])
            continue
        before = getattr(row, "grid_cols_before", 0) or 0  # rows may start after column 1
        grid.append([""] * before + [c.text for c in cells])
    return grid


def _docx_header_rows(table) -> int:
    """Word's own header markers: rows set to "Repeat as header row", else a first row in bold
    when the next is not. Word's default table look flags a "header row" on every table, keys
    and values included, so that flag is not used. 0 leaves it to table_sentences."""
    from docx.oxml.ns import qn

    rows = list(table.rows)
    n = 0
    for row in rows:
        trPr = row._tr.trPr
        mark = trPr.find(qn("w:tblHeader")) if trPr is not None else None
        if mark is None or mark.get(qn("w:val"), "true").lower() in ("0", "false", "off"):
            break
        n += 1
    if n:
        return n

    def bold(row) -> bool:
        seen, runs = set(), []
        for c in row.cells:
            if id(c._tc) not in seen:
                seen.add(id(c._tc))
                runs += [r for p in c.paragraphs for r in p.runs if r.text.strip()]
        return bool(runs) and all(r.bold for r in runs)

    return 1 if len(rows) > 1 and bold(rows[0]) and not bold(rows[1]) else 0


def _docx(data: bytes) -> str:
    """Paragraphs and tables in reading order, so a table is labelled by the heading above it."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(io.BytesIO(data))
    out = []
    heading, above = "", ""  # above: the paragraph directly before, if it was body text
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "tbl":
            table = Table(el, d)
            label = table_label(nearest_heading(heading, above))
            out.extend(table_sentences(_docx_grid(table), _docx_header_rows(table), label))
            above = ""
            continue
        if tag != "p":
            continue
        para = Paragraph(el, d)
        t = para.text.strip()
        if not t:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading") or style == "title":
            level = re.sub(r"\D", "", style) or "1"
            out.append("#" * min(int(level), 4) + " " + t)
            heading, above = t, ""
        else:
            out.append(t)
            above = t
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
    # A table holding another table lays out the page (old sites, email-style templates): its
    # cells are read as blocks, so a price table inside one still gets one sentence per row.
    layout = {t.mem_id for t in root.css("table")
              if any(x.mem_id != t.mem_id for x in t.css("table"))}
    heading, above = "", ""  # nearest heading / text line directly above: label a table's rows
    for n in root.css("h1, h2, h3, h4, p, li, table, tr, td, th, dt, dd, blockquote, pre"):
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
            if n.mem_id not in layout:  # one sentence per row, each value named by its header
                emitted.add(n.mem_id)
                lines.extend(_html_table(n, nearest_heading(heading, above)))
                above = ""
            continue
        owner = _owner_table(n) if n.tag in ("tr", "td", "th") else None
        if owner is not None and owner.mem_id in layout:
            if n.tag == "tr":
                continue
            if any(x.mem_id != n.mem_id for x in n.css("table")):
                # A cell holding a table: its own loose text ("Our fees:") is a line, then the
                # walk goes on inside it (paragraphs, the inner table).
                t = _cell(n.text(deep=False, separator=" ", strip=True))
                if len(t) >= 2:
                    lines.append(t)
                    above = t
                continue
        if n.tag == "tr":  # a row outside any <table> (broken markup): keep its cells together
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
            heading, above = t, ""
        elif tag == "li":
            lines.append("- " + t)
            above = ""
        else:
            lines.append(t)
            above = t
    seen, uniq = set(), []
    for line in lines:  # nested elements produce repeats
        if line not in seen:
            seen.add(line)
            uniq.append(line)
    return title, "\n\n".join(uniq)


def _owner_table(node):
    """The nearest <table> around a node, or None."""
    a = node.parent
    while a is not None and a.tag != "table":
        a = a.parent
    return a


def _span(cell, attr: str, cap: int) -> int:
    try:
        return max(1, min(int(cell.attributes.get(attr) or 1), cap))
    except ValueError:
        return 1


def _html_table(table, heading: str) -> list[str]:
    """<table> -> row sentences (a table holding no other table; see html_to_markdown).
    Header rows: <thead>, else leading rows of only <th>. colspan and rowspan put a cell's
    text under every column and row it covers, so each value keeps its own header. A row of
    one cell across the table is its title (at the top) or a sub-heading."""
    def own(node) -> bool:
        a = _owner_table(node)
        return a is not None and a.mem_id == table.mem_id

    def in_thead(tr) -> bool:
        a = tr.parent
        while a is not None and a.mem_id != table.mem_id:
            if a.tag == "thead":
                return True
            a = a.parent
        return False

    grid: list[list[str]] = []
    kinds, thead = [], []
    carry: dict[int, list] = {}  # column -> [text, tag, rows still to cover] from a rowspan above
    for tr in (t for t in table.css("tr") if own(t)):
        cells = [c for c in tr.iter() if c.tag in ("td", "th")]
        if not cells:
            continue
        if len(cells) == 1 and not carry and _span(cells[0], "colspan", 50) > 1:
            grid.append([cells[0].text(separator=" ", strip=True)])  # one cell across the table
            kinds.append(cells[0].tag == "th")
            thead.append(in_thead(tr))
            continue
        row, tags = [], []

        def take_carried(upto: int | None = None) -> None:
            """Cells covered by a rowspan from a row above: at the current column, or up to
            `upto` (the row's end), with gaps left empty."""
            while carry and (len(row) in carry or (upto is not None and len(row) < upto)):
                col = len(row)
                if col not in carry:
                    row.append("")
                    tags.append("td")
                    continue
                text, tag, left = carry[col]
                row.append(text)
                tags.append(tag)
                if left <= 1:
                    del carry[col]
                else:
                    carry[col][2] = left - 1

        for c in cells:
            take_carried()
            rows_down = _span(c, "rowspan", 200)
            text = c.text(separator=" ", strip=True)
            for _ in range(_span(c, "colspan", 50)):
                if rows_down > 1:
                    carry[len(row)] = [text, c.tag, rows_down - 1]
                row.append(text)
                tags.append(c.tag)
        if carry:
            take_carried(upto=max(carry) + 1)
        grid.append(row)
        kinds.append(all(t == "th" for t in tags))
        thead.append(in_thead(tr))
    lead = sum(1 for _ in takewhile(lambda r: len(r) == 1, grid))  # title rows across the table
    marks = thead if any(thead) else kinds
    n = sum(1 for _ in takewhile(bool, marks[lead:]))
    header_rows = lead + n if n else 0
    cap = next((c for c in table.css("caption") if own(c)), None)
    label = table_label(heading, cap.text(separator=" ", strip=True) if cap else "")
    return table_sentences(grid, header_rows, label)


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


def load_bytes(name: str, data: bytes, source: str | None = None,
               pdf_parser: str | None = None, parse_pdf: bool = True) -> Document:
    """pdf_parser: client.yaml `pdf_parser` ("layout" | "plain"; None = layout if installed).
    parse_pdf=False: never run the layout model here (chat path); use its cached output."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise UnreadableDocument(f"unsupported file type: {ext or name}")
    title = Path(name).stem.replace("_", " ").replace("-", " ").strip()
    warnings: list[str] = []
    try:
        if ext == ".pdf":
            (text, warnings), kind = _pdf_text(name, data, pdf_parser, parse=parse_pdf), "pdf"
        elif ext == ".docx":
            text, kind = _docx(data), "docx"
        elif ext in (".html", ".htm"):
            t, text = html_to_markdown(data.decode("utf-8", errors="replace"))
            title, kind = t or title, "html"
        elif ext == ".csv":
            text, kind = _csv(data), "csv"
        else:
            text = pipe_tables_to_rows(data.decode("utf-8", errors="replace"))
            kind = "txt" if ext == ".txt" else "md"
    except Exception as e:  # corrupt / encrypted files
        raise UnreadableDocument(f"{name}: {e}") from e
    text = clean_text(text)
    if len(text) < 20:
        raise UnreadableDocument(f"{name}: no extractable text (scanned PDF or empty file?)")
    return Document(source=source or name, title=title, text=text, kind=kind, warnings=warnings)


def load_path(path: Path, base: Path, pdf_parser: str | None = None, parse_pdf: bool = True) -> Document:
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
    return load_bytes(path.name, data, source=rel, pdf_parser=pdf_parser, parse_pdf=parse_pdf)

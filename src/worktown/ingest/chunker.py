"""Heading-aware chunker: split on markdown headings, then pack paragraphs to size
with overlap. Each chunk remembers the heading it sits under, and its first line is the
heading path ("Title > Section > Subsection"), so search and the model see where it sits."""
from __future__ import annotations

import fnmatch
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from ..interfaces import Chunk, Document

_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")

# Bump when chunking output changes, so `wt ingest` re-chunks docs whose text did not change.
CHUNKER_VERSION = 7
# On scraped pages, a section shorter than this is joined to its neighbour (see _merge_small).
# Kept low on purpose: real topic sections (one branch, one plan) are ~90-200 chars and must
# stay separate chunks, or a merged chunk's similarity drops under the confidence floor.
# Scraped heading fragments ("re", "think", "build") are ~2-40 chars.
MIN_SECTION_CHARS = 60
# Headings shown above a chunk's text, after the doc title (closest last). A "Features:" list
# reads "Services > On-Site Training > Features:", not just "Features:".
PATH_DEPTH = 3

Section = tuple[str, list[str], str]  # (heading, headings above it, body)


@dataclass
class _Sec:
    level: int  # 1-4 for "#".."####"; 0 = text before the first heading
    heading: str
    path: list[str]  # headings above this one, outermost first
    parent: _Sec | None = None
    lines: list[str] = field(default_factory=list)
    items: list[str] = field(default_factory=list)  # bare sub-headings listed under this one
    is_parent: bool = False
    moved: bool = False

    def own_text(self) -> str:
        return "\n".join(self.lines).strip()

    def body(self) -> str:
        items = "\n".join(f"- {i}" for i in self.items)
        return "\n\n".join(p for p in (self.own_text(), items) if p)


def _sections(text: str, title: str = "") -> list[Section]:
    """Split on headings. A heading with no text of its own is either a parent (deeper headings
    follow, and its name is in their path) or a bare item, such as a card that shows only a name
    ("### Haroon Khan" under "## Our Top Students"). Items are listed under their own parent:
    carrying them into the next section put four students under "Our Expert Coaches".
    A top-level heading with no text (no parent to go to) is carried into the next section as
    context; one that repeats the doc title is dropped (the title starts every chunk)."""
    secs = [_Sec(0, "", [])]
    stack: list[_Sec] = []
    for line in text.split("\n"):
        m = _HEADING.match(line.strip())
        if not m:
            secs[-1].lines.append(line)
            continue
        level = len(m.group(1))
        while stack and stack[-1].level >= level:
            stack.pop()
        sec = _Sec(level, m.group(2).strip(), [s.heading for s in stack], stack[-1] if stack else None)
        stack.append(sec)
        secs.append(sec)

    for i, s in enumerate(secs):
        if s.level == 0 or s.own_text():
            continue
        if i + 1 < len(secs) and secs[i + 1].level > s.level:
            s.is_parent = True
        elif s.parent is not None and s.heading:
            s.parent.items.append(s.heading)
            s.moved = True

    out: list[Section] = []
    carry: list[str] = []
    for s in secs:
        body = s.body()
        if s.moved or (not body and s.is_parent):
            continue
        if not body:
            if s.heading and s.heading.casefold() != title.strip().casefold():
                carry.append(s.heading)
            continue
        if carry:
            body = "\n".join(carry) + "\n\n" + body
            carry = []
        out.append((s.heading, s.path, body))
    if carry:  # headings at the very end with no text after them
        if out:
            h, p, b = out[-1]
            out[-1] = (h, p, b + "\n\n" + "\n".join(carry))
        else:
            out.append(("", [], "\n".join(carry)))
    return out


def _merge_small(sections: list[Section], size: int, web: bool = False) -> list[Section]:
    """Scraped pages only (web=True): websites turn every styled line into a heading, so one
    page becomes dozens of few-word sections. A section under MIN_SECTION_CHARS is joined to its
    neighbour while the result fits in one chunk; the larger side keeps its heading and the
    other heading stays in the text. Uploaded docs keep every author heading, so a one-line FAQ
    answer ("## Wifi") stays its own chunk. A small section is folded forward only into a
    section of its own parent; at a topic boundary it goes back into the section before it
    (a stats line must not open the next topic, "Our Top Students")."""
    if not web:
        return sections
    out: list[Section] = []
    for h, path, body in sections:
        if out:
            ph, ppath, pb = out[-1]
            block = f"{h}\n{body}" if h else body
            if len(pb) + len(block) + 2 <= size:
                if len(block) < MIN_SECTION_CHARS:  # small newcomer: append under the previous heading
                    out[-1] = (ph, ppath, f"{pb}\n\n{block}")
                    continue
                if len(pb) < MIN_SECTION_CHARS and path[:len(ppath)] == ppath:
                    out[-1] = (h, path, f"{ph}\n{pb}".strip() + f"\n\n{body}")  # small previous: fold it in
                    continue
            if len(pb) < MIN_SECTION_CHARS and len(out) > 1 and len(out[-2][2]) + len(pb) + len(ph) + 3 <= size:
                qh, qpath, qb = out[-2]
                out[-2] = (qh, qpath, f"{qb}\n\n{ph}\n{pb}".rstrip())  # small previous: back into its predecessor
                out.pop()
        out.append((h, path, body))
    return out


def _split_long(par: str, size: int) -> list[str]:
    if len(par) <= size:
        return [par]
    sentences = re.split(r"(?<=[.!?۔])\s+", par)
    out, cur = [], ""
    for s in sentences:
        while len(s) > size:  # pathological long "sentence"
            out.append(s[:size])
            s = s[size:]
        if len(cur) + len(s) + 1 > size and cur:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


# ---- document types: each kind of document is chunked its own way --------------------------
# A table row that names at least two of its columns: from loaders.table_sentences, led by the
# table's label ("Price list > Weekend: Plan: Weekend, Fee: PKR 5,000"), or a CSV row
# ("Plan: Weekend; Fee: 5,000"). A lone "Pages: 320" is not one: it could be any text.
_ROW = re.compile(r"^(?!- |#)(?:(?P<label>[^:\n]{1,160}): )?[^:;,\n]{1,60}: [^\n]*?[,;] [^:;,\n]{1,60}: \S")
# "- Field: value": one field of a list item (coach, product, tournament from a JSON API).
_FIELD = re.compile(r"^\s*- [^:\n]{1,60}:\s")
# Table rows up to this long are grouped (up to TABLE_GROUP_ROWS from one table) into a chunk;
# a lone short row ("Plan: Weekend; Fee: 5,000") is too little text to rank well on its own.
TABLE_GROUP_CHARS = 120
TABLE_GROUP_ROWS = 5


def is_row_line(line: str) -> bool:
    return bool(_ROW.match(line.strip()))


def _row_label(line: str) -> str:
    """The label a row starts with (its table's heading, caption or sub-heading), or ""."""
    m = _ROW.match(line.strip())
    return (m.group("label") or "") if m else ""


def doc_type(doc: Document, overrides: dict[str, str] | None = None) -> str:
    """faq | table | list | text. A client's `doc_types` globs (over the doc's path or
    URL, or its file name) win; otherwise the shape of the text decides. No client logic here."""
    names = [doc.source.lower(), PurePosixPath(doc.source).name.lower()]
    for pattern, kind in (overrides or {}).items():
        if any(fnmatch.fnmatch(n, pattern.lower()) for n in names):
            return kind
    if doc.kind == "csv":
        return "table"
    heads = [m.group(2).strip() for m in map(_HEADING.match, doc.text.split("\n")) if m]
    questions = [h for h in heads if h.endswith("?")]
    if len(questions) >= 3 and len(questions) >= 0.5 * len(heads):
        return "faq"
    lines = [ln.strip() for ln in doc.text.split("\n") if ln.strip() and not _HEADING.match(ln.strip())]
    rows = [ln for ln in lines if is_row_line(ln)]
    if len(rows) >= 3 and len(rows) >= 0.6 * len(lines):
        return "table"
    secs = [b for h, _, b in _sections(doc.text, doc.title) if h]

    def fields(body: str) -> bool:
        ls = [ln for ln in body.split("\n") if ln.strip()]
        return bool(ls) and sum(bool(_FIELD.match(ln)) for ln in ls) >= 0.6 * len(ls)

    if len(secs) >= 3 and sum(map(fields, secs)) >= 0.7 * len(secs):
        return "list"
    return "text"


def _pack(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Paragraphs -> chunk bodies up to `size`, repeating whole sentences as overlap."""
    out, buf = [], ""
    for piece in pieces:
        if buf and len(buf) + len(piece) + 2 > size:
            out.append(buf)
            tail = _overlap_tail(buf, overlap)
            buf = f"{tail}\n\n{piece}".strip() if tail else piece
        else:
            buf = f"{buf}\n\n{piece}".strip()
    if buf:
        out.append(buf)
    return out


def _paragraphs(body: str, size: int) -> list[str]:
    pieces: list[str] = []
    for p in (p.strip() for p in re.split(r"\n\s*\n", body)):
        if p:
            pieces.extend(_split_long(p, size))
    return pieces


def _table_bodies(body: str, size: int) -> list[str]:
    """One row per chunk; short rows grouped (TABLE_GROUP_ROWS max) but never across two tables:
    any other text between rows, or a new row label, ends a table. Text that is not a row is packed as usual."""
    units: list[tuple[bool, str]] = []  # (is_row, text)
    for p in (p.strip() for p in re.split(r"\n\s*\n", body)):
        if not p:
            units.append((False, ""))  # keeps tables apart
            continue
        ls = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if all(is_row_line(ln) for ln in ls):
            units.extend((True, ln) for ln in ls)
        else:
            units.append((False, p))
    out: list[str] = []
    group: list[str] = []
    text: list[str] = []

    def flush_group():
        if group:
            out.append("\n".join(group))
            group.clear()

    def flush_text():
        if text:
            out.extend(_pack([x for t in text for x in _split_long(t, size)], size, 0))
            text.clear()

    for is_row, t in units:
        if not is_row:
            flush_group()
            if t:
                text.append(t)
            continue
        flush_text()
        fits = len(t) <= TABLE_GROUP_CHARS and len(group) < TABLE_GROUP_ROWS \
            and sum(len(g) + 1 for g in group) + len(t) <= size
        if group and (not fits or _row_label(t) != _row_label(group[-1])):
            flush_group()
        if len(t) > TABLE_GROUP_CHARS:
            out.extend(_split_long(t, size))
        else:
            group.append(t)
    flush_group()
    flush_text()
    return out


def chunk_document(doc: Document, tenant_id: str, size: int = 900, overlap: int = 150,
                   company: str = "", kind: str | None = None) -> list[Chunk]:
    """company: named in a chunk's first line when the doc title lacks it (see _context).
    kind: faq | table | list | text (default: detected, see doc_type). Every kind keeps the
    heading-path first line; only where chunks start and end differs:
      faq   one question and its answer per chunk; a long answer is split and every part
            repeats the question (it is the heading, so it is in each part's first line)
      table one row per chunk, short rows of the same table grouped (_table_bodies)
      list  one item (coach, product, event) per chunk, all its fields together
      text  sections packed to size with whole-sentence overlap (the original chunker)"""
    kind = kind or doc_type(doc)
    chunks: list[Chunk] = []
    sections = _sections(doc.text, doc.title)
    if kind == "text":
        sections = _merge_small(sections, size, web=doc.kind == "web")
    for heading, path, body in sections:
        if kind == "table":
            bodies = _table_bodies(body, size)
        elif kind in ("faq", "list"):  # an answer or an item is never mixed with the next one
            bodies = _pack(_paragraphs(body, size), size, 0)
        else:
            bodies = _pack(_paragraphs(body, size), size, overlap)
        if not bodies and heading:
            bodies = [heading]
        for b in bodies:
            chunks.append(_make(doc, tenant_id, heading, path, b, len(chunks), company, kind))
    return chunks


def _overlap_tail(buf: str, overlap: int) -> str:
    """The end of a full chunk to repeat at the start of the next: whole sentences only, up to
    `overlap` chars. A raw character cut started chunks mid-sentence ("...race to control the
    future - and what it means"), text that reads as noise to search and to the model."""
    if overlap <= 0:
        return ""
    sentences = re.split(r"(?<=[.!?۔])\s+|\n+", buf.strip())
    tail: list[str] = []
    for s in reversed(sentences):
        s = s.strip()
        if not s:
            continue
        if sum(len(t) + 1 for t in tail) + len(s) > overlap:
            break
        tail.insert(0, s)
    return " ".join(tail)


def _context(title: str, path: list[str], heading: str, company: str = "") -> str:
    """First line of a chunk: the doc title, then up to PATH_DEPTH headings above the text.
    A title without the company's name gets it ("Acme - price list"): questions about the
    business are searched with its name (retrieval.business_query), and a chunk without it,
    like a coach list from the site's API or an uploaded PDF, ranked below every web page."""
    crumbs = [h for h in (*path, heading) if h and h.casefold() != title.strip().casefold()]
    lead = title
    if company.strip() and company.strip().casefold() not in title.casefold():
        lead = f"{company.strip()} - {title}" if title.strip() else company.strip()
    return " > ".join([lead, *crumbs[-PATH_DEPTH:]])


def _make(doc: Document, tenant_id: str, heading: str, path: list[str], text: str, ordinal: int,
          company: str = "", kind: str = "text") -> Chunk:
    # The embedded/indexed text starts with the heading path so retrieval sees context.
    full = f"{_context(doc.title, path, heading, company)}\n{text}"
    h = hashlib.sha256(f"{doc.source}\x00{ordinal}\x00{full}".encode()).hexdigest()[:32]
    return Chunk(tenant_id=tenant_id, source=doc.source, title=doc.title, heading=heading,
                 text=full, ordinal=ordinal, content_hash=h, doc_type=kind)

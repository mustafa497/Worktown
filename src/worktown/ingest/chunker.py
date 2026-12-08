"""Heading-aware chunker: split on markdown headings, then pack paragraphs to size
with overlap. Each chunk remembers the heading it sits under, and its first line is the
heading path ("Title > Section > Subsection"), so search and the model see where it sits."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from ..interfaces import Chunk, Document

_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")

# Bump when chunking output changes, so `wt ingest` re-chunks docs whose text did not change.
CHUNKER_VERSION = 5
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


def chunk_document(doc: Document, tenant_id: str, size: int = 900, overlap: int = 150,
                   company: str = "") -> list[Chunk]:
    """company: named in a chunk's first line when the doc title lacks it (see _context)."""
    chunks: list[Chunk] = []
    ordinal = 0
    sections = _merge_small(_sections(doc.text, doc.title), size, web=doc.kind == "web")
    for heading, path, body in sections:
        pars = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        pieces: list[str] = []
        for p in pars:
            pieces.extend(_split_long(p, size))
        buf = ""
        for piece in pieces:
            if buf and len(buf) + len(piece) + 2 > size:
                chunks.append(_make(doc, tenant_id, heading, path, buf, ordinal, company))
                ordinal += 1
                tail = _overlap_tail(buf, overlap)
                buf = f"{tail}\n\n{piece}".strip() if tail else piece
            else:
                buf = f"{buf}\n\n{piece}".strip()
        if buf or (heading and not pieces):
            chunks.append(_make(doc, tenant_id, heading, path, buf or heading, ordinal, company))
            ordinal += 1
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
          company: str = "") -> Chunk:
    # The embedded/indexed text starts with the heading path so retrieval sees context.
    full = f"{_context(doc.title, path, heading, company)}\n{text}"
    h = hashlib.sha256(f"{doc.source}\x00{ordinal}\x00{full}".encode()).hexdigest()[:32]
    return Chunk(tenant_id=tenant_id, source=doc.source, title=doc.title, heading=heading,
                 text=full, ordinal=ordinal, content_hash=h)

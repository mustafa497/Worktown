"""Change 1: PDFs and tables read by layout. Every table row becomes one sentence that names
each value's column, labelled with the table's heading/caption; the layout PDF path falls back
to plain text (never drops the document) and caches its output by file content hash."""
import io
from types import SimpleNamespace

import pytest

from worktown.ingest import loaders as L
from worktown.ingest.loaders import html_to_markdown, load_bytes, pipe_tables_to_rows, table_sentences

HEADERS = ("Plan", "Duration", "Fee")
ROWS = (("Weekend", "3 months", "PKR 5,000"), ("Weekday", "6 months", "PKR 9,000"),
        ("Summer camp", "6 weeks", "PKR 4,500"))
WINTER = (("Winter camp", "4 weeks", "PKR 3,500"),)


def table_pdf() -> bytes:
    """A one-page PDF: heading "Price list" above a ruled 3-column table (HEADERS, ROWS)."""
    x0, widths, top, h = 72, (150, 120, 120), 680, 24
    ops = ["BT /F1 18 Tf 72 720 Td (Price list) Tj ET", "0.5 w"]
    lines = [HEADERS, *ROWS]
    xs = [x0]
    for w in widths:
        xs.append(xs[-1] + w)
    for i in range(len(lines) + 1):  # horizontal rules
        y = top - i * h
        ops.append(f"{xs[0]} {y} m {xs[-1]} {y} l S")
    for x in xs:  # vertical rules
        ops.append(f"{x} {top} m {x} {top - len(lines) * h} l S")
    for r, row in enumerate(lines):
        font = "/F2" if r == 0 else "/F1"
        for c, cell in enumerate(row):
            ops.append(f"BT {font} 11 Tf {xs[c] + 6} {top - (r + 1) * h + 8} Td ({cell}) Tj ET")
    stream = "\n".join(ops).encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    out = io.BytesIO()  # not BytesIO(header): that starts at 0 and the objects overwrite the header
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + o + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def _assert_row_sentences(text: str, rows=ROWS):
    """Each row is one line holding all three headers next to its values."""
    for plan, dur, fee in rows:
        line = next(ln for ln in text.splitlines() if f"Plan: {plan}" in ln)
        assert f"Plan: {plan}, Duration: {dur}, Fee: {fee}" in line, line
        assert line.startswith("Price list"), line  # labelled by the heading above the table


def _fake_docling_doc(title_label: str = "section_header", rows=ROWS):
    """Duck-typed stand-in for a DoclingDocument of table_pdf(): the parts our walker reads.
    title_label="text" is what real Docling returned for the fixture's "Price list" line."""
    def cell(t, head=False):
        return SimpleNamespace(text=t, column_header=head)
    grid = [[cell(h, True) for h in HEADERS]] + [[cell(v) for v in r] for r in rows]
    items = [
        SimpleNamespace(label="page_header", text="Acme Academy - page 1"),
        SimpleNamespace(label=title_label, level=1, text="Price list"),
        SimpleNamespace(label="picture", text=""),  # real Docling also reported an empty picture here
        SimpleNamespace(label="table", data=SimpleNamespace(grid=grid), captions=[],
                        caption_text=lambda doc: ""),
        SimpleNamespace(label="text", text="Fees are paid monthly."),
    ]
    return SimpleNamespace(iterate_items=lambda **kw: [(i, 0) for i in items],
                           export_to_dict=lambda: {"fake": True})


@pytest.fixture
def layout_ok(monkeypatch, workspace):
    """Docling 'installed', returning the fake document; counts conversions."""
    calls = []
    monkeypatch.setattr(L, "docling_available", lambda: True)
    monkeypatch.setattr(L, "_docling_document", lambda data: calls.append(data) or _fake_docling_doc(
        rows=WINTER if b"Winter" in data else ROWS))
    return calls


def _real_doc():
    """A real DoclingDocument: a running footer (furniture), a captioned table with a
    sub-heading row across it, and the same table continued on page 2 without its header."""
    dc = pytest.importorskip("docling_core.types.doc")

    def prov(page):
        return dc.ProvenanceItem(page_no=page, bbox=dc.BoundingBox(l=0, t=10, r=10, b=0), charspan=(0, 1))

    def data(rows, header_rows=0, spans=()):
        cells = []
        for i, row in enumerate(rows):
            if i in spans:  # one cell across the table
                cells.append(dc.TableCell(text=row[0], start_row_offset_idx=i, end_row_offset_idx=i + 1,
                                          start_col_offset_idx=0, end_col_offset_idx=3, col_span=3))
                continue
            cells += [dc.TableCell(text=t, start_row_offset_idx=i, end_row_offset_idx=i + 1,
                                   start_col_offset_idx=j, end_col_offset_idx=j + 1,
                                   column_header=i < header_rows) for j, t in enumerate(row)]
        return dc.TableData(num_rows=len(rows), num_cols=3, table_cells=cells)

    doc = dc.DoclingDocument(name="fees")
    for page in (1, 2):
        doc.add_page(page_no=page, size=dc.Size(width=600, height=800))
        doc.add_text(label=dc.DocItemLabel.PAGE_FOOTER, text=f"Call 0300-1234567 | Page {page} of 2",
                     prov=prov(page), content_layer=dc.ContentLayer.FURNITURE)
    doc.add_title(text="Acme Academy", prov=prov(1))
    doc.add_text(label=dc.DocItemLabel.TEXT, text="Price list", prov=prov(1))
    cap = doc.add_text(label=dc.DocItemLabel.CAPTION, text="Fees 2026", prov=prov(1))
    doc.add_table(data=data([list(HEADERS), ["Weekend programmes", "", ""], list(ROWS[0])],
                            header_rows=1, spans={1}), caption=cap, prov=prov(1))
    doc.add_table(data=data([list(ROWS[1])]), prov=prov(2))
    return doc


def test_fixture_pdf_is_a_real_pdf():
    from pypdf import PdfReader

    pdf = table_pdf()
    assert pdf.startswith(b"%PDF-1.4\n")  # strict parsers (docling-parse) need the header intact
    xref = int(pdf.rsplit(b"startxref\n", 1)[1].split(b"\n")[0])
    assert pdf[xref:xref + 4] == b"xref"  # offsets point where they say
    text = PdfReader(io.BytesIO(pdf), strict=True).pages[0].extract_text()
    assert "Price list" in text and "PKR 5,000" in text


def test_layout_pdf_rows_carry_all_three_headers(layout_ok):
    doc = load_bytes("price-list.pdf", table_pdf(), pdf_parser="layout")
    _assert_row_sentences(doc.text)
    assert "## Price list" in doc.text  # headings stay markdown headings for the chunker
    assert doc.text.startswith("Acme Academy") and "page 1" not in doc.text  # running header once
    assert doc.warnings == [] and doc.kind == "pdf"


def test_layout_parse_is_cached_by_content_hash(layout_ok):
    pdf = table_pdf()
    first = load_bytes("a.pdf", pdf, pdf_parser="layout").text
    again = load_bytes("renamed.pdf", pdf, pdf_parser="layout").text  # same bytes, new name
    assert again == first and len(layout_ok) == 1
    load_bytes("b.pdf", pdf.replace(b"Summer camp", b"Winter camp"), pdf_parser="layout")
    assert len(layout_ok) == 2  # changed file is parsed again


def test_converter_change_reuses_saved_docling_output(monkeypatch, workspace):
    """The model's output is saved apart from our converted text: changing the conversion code
    re-converts from it in milliseconds instead of re-running the model (and never serves text
    from the old code)."""
    calls = []
    real = _real_doc()
    monkeypatch.setattr(L, "docling_available", lambda: True)
    monkeypatch.setattr(L, "_docling_document", lambda data: calls.append(1) or real)
    first = load_bytes("fees.pdf", table_pdf(), pdf_parser="layout").text
    monkeypatch.setattr(L, "_CODE", "new-converter")
    monkeypatch.setattr(L, "docling_to_markdown", lambda doc: "# Converted again\n\n" + doc.name)
    again = load_bytes("fees.pdf", table_pdf(), pdf_parser="layout").text
    assert len(calls) == 1 and again != first and "Converted again" in again


def test_damaged_saved_output_is_parsed_again(monkeypatch, workspace):
    calls = []
    real = _real_doc()
    monkeypatch.setattr(L, "docling_available", lambda: True)
    monkeypatch.setattr(L, "_docling_document", lambda data: calls.append(1) or real)
    json_path, text_path = L._parse_cache(table_pdf())
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text('{"truncated', encoding="utf-8")
    doc = load_bytes("fees.pdf", table_pdf(), pdf_parser="layout")
    assert len(calls) == 1 and doc.warnings == [] and "Plan: Weekend" in doc.text


def test_cache_writes_are_atomic(monkeypatch, workspace, caplog):
    target = L._parse_cache(b"x")[1]
    L._write_atomic(target, "whole text")
    assert target.read_text(encoding="utf-8") == "whole text"
    assert not list(target.parent.glob("*.tmp"))  # nothing half-written left behind

    def disk_full(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(L.os, "replace", disk_full)
    L._write_atomic(target, "new text")  # a failed write is logged, never raised
    assert target.read_text(encoding="utf-8") == "whole text" and "disk full" in caplog.text
    assert not list(target.parent.glob("*.tmp"))


def test_docling_missing_falls_back_to_plain_text(monkeypatch, workspace):
    monkeypatch.setattr(L, "docling_available", lambda: False)
    doc = load_bytes("price-list.pdf", table_pdf(), pdf_parser="layout")
    assert "PKR 5,000" in doc.text and "# Page 1" in doc.text  # pypdf output, document kept
    assert doc.warnings and "Docling" in doc.warnings[0]


def test_docling_failure_falls_back_to_plain_text(monkeypatch, workspace):
    def boom(data):
        raise RuntimeError("bad page")
    monkeypatch.setattr(L, "docling_available", lambda: True)
    monkeypatch.setattr(L, "_docling_document", boom)
    doc = load_bytes("price-list.pdf", table_pdf(), pdf_parser="layout")
    assert "PKR 5,000" in doc.text and "bad page" in doc.warnings[0]


def test_parser_choice(monkeypatch, workspace):
    monkeypatch.setattr(L, "_docling_document", lambda data: pytest.fail("plain must not call Docling"))
    monkeypatch.setattr(L, "docling_available", lambda: True)
    assert "# Page 1" in load_bytes("p.pdf", table_pdf(), pdf_parser="plain").text
    monkeypatch.setattr(L, "docling_available", lambda: False)
    doc = load_bytes("p.pdf", table_pdf())  # unset + no Docling: plain, and no warning
    assert doc.warnings == [] and "# Page 1" in doc.text
    assert L.resolve_pdf_parser(None) == "plain"


def test_ingest_reports_the_fallback_warning(monkeypatch, workspace, store, embedder):
    from worktown.config import load_client
    from worktown.ingest.pipeline import run_ingest

    cfg = load_client("demo")
    (cfg.docs_dir / "price-list.pdf").write_bytes(table_pdf())
    cfg.pdf_parser = "layout"
    monkeypatch.setattr(L, "docling_available", lambda: False)
    events = list(run_ingest(cfg, store=store, embedder=embedder))
    assert any(e.get("source") == "price-list.pdf" and e["stage"] == "index" for e in events)
    assert any("Docling" in w for w in events[-1]["warnings"])


def test_build_releases_the_layout_model(monkeypatch, workspace, store, embedder):
    """The API process runs Builds and answers customers: the ~1.2 GB model must not stay."""
    from worktown.config import load_client
    from worktown.ingest.pipeline import run_ingest

    monkeypatch.setattr(L, "_converter", object())  # as left by a layout parse
    list(run_ingest(load_client("demo"), store=store, embedder=embedder))
    assert L._converter is None


def test_customer_turns_never_run_the_layout_model(monkeypatch, workspace, store, embedder):
    """CAG loads every doc on a customer turn. A PDF uploaded but not built yet is read as
    plain text there; after a Build the turn gets the laid-out rows from the parse cache."""
    from worktown.cag import load_cached_knowledge
    from worktown.config import load_client
    from worktown.ingest.pipeline import run_ingest

    def not_on_a_turn(data):
        pytest.fail("Docling ran on a customer turn")

    cfg = load_client("demo")
    cfg.cag.pinned = ["price-list.pdf", "winter.pdf"]
    (cfg.docs_dir / "price-list.pdf").write_bytes(table_pdf())
    monkeypatch.setattr(L, "docling_available", lambda: True)
    monkeypatch.setattr(L, "_docling_document", not_on_a_turn)
    before = load_cached_knowledge(cfg).text
    assert "PKR 5,000" in before and "Plan: Weekend" not in before  # plain text until built

    def build():
        monkeypatch.setattr(L, "_docling_document", lambda data: _fake_docling_doc(
            rows=WINTER if b"Winter" in data else ROWS))
        list(run_ingest(cfg, store=store, embedder=embedder))
        monkeypatch.setattr(L, "_docling_document", not_on_a_turn)

    build()
    assert "Plan: Weekend, Duration: 3 months, Fee: PKR 5,000" in load_cached_knowledge(cfg).text
    # A second PDF, built later into the same parse cache, reaches the turn too.
    (cfg.docs_dir / "winter.pdf").write_bytes(table_pdf().replace(b"Summer camp", b"Winter camp"))
    assert "Plan: Winter camp" not in load_cached_knowledge(cfg).text
    build()
    assert "Plan: Winter camp, Duration: 4 weeks, Fee: PKR 3,500" in load_cached_knowledge(cfg).text


def test_real_docling_document_footer_sections_and_continued_table():
    md = L.docling_to_markdown(_real_doc())
    assert md.startswith("Call 0300-1234567") and md.count("0300-1234567") == 1  # footer once
    assert "Page 1" not in md
    assert ("Acme Academy > Price list > Fees 2026 > Weekend programmes: "
            "Plan: Weekend, Duration: 3 months, Fee: PKR 5,000") in md
    # Page 2 continues the table without its header row: it keeps the header and sub-heading.
    assert ("Acme Academy > Price list > Fees 2026 > Weekend programmes: "
            "Plan: Weekday, Duration: 6 months, Fee: PKR 9,000") in md
    assert "Fees 2026\n" not in md + "\n"  # the caption labels the rows, not a line of its own


def test_html_table_rows_name_their_headers():
    html = """<main><h2>Price list</h2><table><thead><tr><th>Plan</th><th>Duration</th><th>Fee</th></tr>
      </thead><tbody>""" + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in ROWS) + \
        "</tbody></table></main>"
    _, md = html_to_markdown(html)
    _assert_row_sentences(md)


def test_html_caption_key_value_and_layout_tables():
    html = """<main><h2>Price list</h2>
      <table><caption>Weekend Programme</caption><tr><th>Plan</th><th>Fee</th></tr>
        <tr><td>Weekend</td><td>PKR 5,000</td></tr></table>
      <h3>Book details</h3><table><tr><th>Pages</th><td>320</td></tr><tr><th>Author</th><td>Jane</td></tr></table>
      <table><tr><td>Free delivery</td><td>Cash on delivery</td><td>Easy returns</td></tr></table></main>"""
    _, md = html_to_markdown(html)
    assert "Price list > Weekend Programme: Plan: Weekend, Fee: PKR 5,000" in md
    assert "Book details: Pages: 320" in md and "Book details: Author: Jane" in md
    assert "Free delivery | Cash on delivery | Easy returns" in md  # a layout row is plain text


def test_html_rowspan_keeps_values_under_their_headers():
    html = """<main><h2>Price list</h2><table>
      <tr><th>Plan</th><th>Duration</th><th>Fee</th></tr>
      <tr><td>Weekend</td><td rowspan="2">3 months</td><td>PKR 5,000</td></tr>
      <tr><td>Weekday</td><td>PKR 9,000</td></tr>
      <tr><td rowspan="2">Summer camp</td><td>6 weeks</td><td>PKR 4,500</td></tr>
      <tr><td>3 weeks</td><td>PKR 2,500</td></tr></table></main>"""
    _, md = html_to_markdown(html)
    assert "Plan: Weekday, Duration: 3 months, Fee: PKR 9,000" in md  # not "Duration: PKR 9,000"
    assert "Plan: Summer camp, Duration: 3 weeks, Fee: PKR 2,500" in md


def test_html_spanning_rows_title_subheading_and_note():
    html = """<main><h2>Fees</h2><table>
      <tr><th colspan="3">Price list 2026</th></tr>
      <tr><th>Plan</th><th>Duration</th><th>Fee</th></tr>
      <tr><th colspan="3">Weekend Programme</th></tr>
      <tr><td>Weekend</td><td>3 months</td><td>PKR 5,000</td></tr>
      <tr><td colspan="3">* Fees include registration.</td></tr></table>
      <h2>Hours</h2><table><tr><th>Day</th><th>Morning</th><th>Evening</th></tr>
      <tr><td>Sunday</td><td colspan="2">Closed</td></tr></table></main>"""
    _, md = html_to_markdown(html)
    assert ("Fees > Price list 2026 > Weekend Programme: Plan: Weekend, Duration: 3 months, "
            "Fee: PKR 5,000") in md
    assert "Fees > Price list 2026: * Fees include registration." in md  # a note row is kept
    assert "Plan Weekend Programme" not in md  # a sub-heading is not part of the header
    assert "Hours: Day: Sunday, Morning: Closed, Evening: Closed" in md  # a span covers both


def test_html_table_inside_a_layout_table_gets_row_sentences():
    html = """<main><h2>Academy</h2><table><tr>
      <td>Welcome to our academy. We teach chess.</td>
      <td>Our fees:<table><tr><th>Plan</th><th>Fee</th></tr><tr><td>Weekend</td><td>PKR 5,000</td></tr>
      </table></td></tr></table></main>"""
    _, md = html_to_markdown(html)
    assert "Welcome to our academy. We teach chess." in md
    assert "Academy > Our fees: Plan: Weekend, Fee: PKR 5,000" in md


def test_unmarked_grid_gets_no_invented_header():
    html = """<main><table><tr><td>Almond Granola Rs.550</td><td>Chia Pudding Rs.450</td>
      <td>Oat Bars Rs.300</td></tr><tr><td>Muesli Rs.600</td><td>Honey Rs.900</td><td>Dates Rs.700</td></tr>
      </table></main>"""
    _, md = html_to_markdown(html)
    assert "Almond Granola Rs.550 | Chia Pudding Rs.450 | Oat Bars Rs.300" in md
    assert "Rs.550:" not in md  # a product is never made a column name


def test_title_line_directly_above_a_table_labels_its_rows():
    # Docling labels a lone "Price list" line as text, not a heading: it still labels the rows.
    _assert_row_sentences(L.docling_to_markdown(_fake_docling_doc(title_label="text")))
    table = "<table><tr><th>Plan</th><th>Fee</th></tr><tr><td>Weekend</td><td>PKR 5,000</td></tr></table>"
    _, md = html_to_markdown(f"<main><h2>Academy</h2><p><strong>Fees</strong></p>{table}</main>")
    assert "Academy > Fees: Plan: Weekend, Fee: PKR 5,000" in md
    # A sentence above the table is text, not a title: the real heading labels the rows.
    _, md = html_to_markdown(f"<main><h2>Academy</h2><p>All fees are paid at the front desk.</p>{table}</main>")
    assert "Academy: Plan: Weekend, Fee: PKR 5,000" in md


def test_rows_never_lose_their_headers():
    # Repeated header row (PDF page break) is dropped; a column with no header keeps its value
    # under no invented name.
    out = table_sentences([["Plan", "Fee", ""], ["A", "1", "x"], ["Plan", "Fee", ""]], 1, "Fees")
    assert out == ["Fees: Plan: A, Fee: 1, x"]


def test_header_rows_counted_after_empty_rows_and_never_all_rows():
    # The source marks one header row, but it is empty: the names in the next row are used.
    out = table_sentences([["", "", ""], ["Plan", "Duration", "Fee"], list(ROWS[0])], 1)
    assert out == ["Plan: Weekend, Duration: 3 months, Fee: PKR 5,000"]
    # Every row marked as a header (a misdetection) still gives row sentences.
    assert table_sentences([list(HEADERS), list(ROWS[0])], 2) == out


def test_markdown_pipe_table_upload():
    md = "# Fees\n\n## Price list\n\n| Plan | Duration | Fee |\n|---|---|---:|\n" + \
        "".join(f"| {a} | {b} | {c} |\n" for a, b, c in ROWS) + "\nPay at the desk."
    doc = load_bytes("fees.md", md.encode())
    _assert_row_sentences(doc.text)
    assert "|" not in doc.text and "Pay at the desk." in doc.text
    assert "Plan: A, Fee: 1" in pipe_tables_to_rows("| Plan | Fee |\n|-|:-:|\n| A | 1 |")  # short dashes are GFM


def test_heading_underline_with_a_pipe_is_not_a_table():
    md = "Plans | Pricing\n---\nWe have two plans.\n\n| Plan | Fee |\n|---|---|\n| A | 1 |"
    out = pipe_tables_to_rows(md)
    assert out.startswith("Plans | Pricing\n---\n")  # one "---" cell under two headers: not GFM
    assert "Plan: A, Fee: 1" in out


def _docx_bytes(build) -> bytes:
    import docx

    d = docx.Document()
    build(d)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_docx_table_rows_follow_their_heading():
    def build(d):
        d.add_heading("Price list", level=2)
        t = d.add_table(rows=1 + len(ROWS), cols=3)
        for r, row in enumerate([HEADERS, *ROWS]):
            for c, v in enumerate(row):
                t.cell(r, c).text = v
        d.add_paragraph("Fees are paid monthly.")
    doc = load_bytes("fees.docx", _docx_bytes(build))
    _assert_row_sentences(doc.text)
    assert doc.text.index("Plan: Summer camp") < doc.text.index("Fees are paid monthly.")  # reading order


def test_docx_key_value_table_is_not_read_under_its_first_row():
    # Word flags a "header row" on every new table; a contact table has none.
    def build(d):
        d.add_heading("Contact", level=2)
        t = d.add_table(rows=3, cols=2)
        for r, (k, v) in enumerate([("Phone", "0300-1234567"), ("Email", "info@example.com"),
                                    ("Address", "Plot 44, Lahore")]):
            t.cell(r, 0).text, t.cell(r, 1).text = k, v
    text = load_bytes("contact.docx", _docx_bytes(build)).text
    assert "Contact: Phone: 0300-1234567" in text and "Contact: Address: Plot 44, Lahore" in text
    assert "Phone: Email" not in text


def test_docx_marked_header_merged_rows_and_cells():
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    def build(d):
        d.add_heading("Price list", level=2)
        t = d.add_table(rows=4, cols=2)
        t.cell(0, 0).text, t.cell(0, 1).text = "Item", "Price"
        trPr = t.rows[0]._tr.get_or_add_trPr()  # Word's "Repeat as header row"
        trPr.append(OxmlElement("w:tblHeader"))
        t.cell(1, 0).merge(t.cell(1, 1)).text = "Hot drinks"  # one cell across: a sub-heading
        t.cell(2, 0).text, t.cell(2, 1).text = "Tea", "Rs 100"
        t.cell(3, 0).text, t.cell(3, 1).text = "Green tea", "Rs 150"

        d.add_heading("Courses", level=2)
        t = d.add_table(rows=3, cols=3)
        for c, v in enumerate(HEADERS):
            t.cell(0, c).text = v
            t.cell(0, c).paragraphs[0].runs[0].bold = True  # a bold first row is a header
        t.cell(1, 0).text, t.cell(2, 0).text = "Weekend", "Weekday"
        t.cell(1, 1).merge(t.cell(2, 1)).text = "3 months"  # merged down: both rows get it
        t.cell(1, 2).text, t.cell(2, 2).text = "PKR 5,000", "PKR 9,000"
    text = load_bytes("fees.docx", _docx_bytes(build)).text
    assert "Price list > Hot drinks: Item: Tea, Price: Rs 100" in text
    assert "Price list > Hot drinks: Item: Green tea, Price: Rs 150" in text
    assert "Courses: Plan: Weekday, Duration: 3 months, Fee: PKR 9,000" in text


def test_real_docling_reads_the_fixture_table(workspace):
    """Runs the real layout model when the optional `layout` extra is installed
    (uv sync --extra layout); lightweight installs skip it."""
    pytest.importorskip("docling")
    doc = load_bytes("price-list.pdf", table_pdf(), pdf_parser="layout")
    assert doc.warnings == [], doc.warnings
    _assert_row_sentences(doc.text)
    assert L._parse_cache(table_pdf())[0].exists()  # the model's output is saved for re-conversion

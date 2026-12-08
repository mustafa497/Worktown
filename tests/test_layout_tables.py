"""Change 1 (RAGFlow idea): tables stay tables. Every table, in any format, becomes one line per
row that names its columns, so a value is never separated from its header."""
import io

import pytest

from worktown.ingest import loaders
from worktown.ingest.loaders import docling_to_markdown, load_bytes, md_tables_to_rows, table_lines


def _pdf_with_table() -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4)
    t = Table([["Plan", "Duration", "Fee"],
               ["Weekend", "3 months", "PKR 5,000"],
               ["Weekday", "6 months", "PKR 9,000"]])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    doc.build([Paragraph("Our programmes are taught at the main branch.", getSampleStyleSheet()["Normal"]), t])
    return buf.getvalue()


def test_table_lines_repeat_headers_on_every_row():
    rows = [["Plan", "Fee"], ["Weekend", "5,000"], ["Plan", "Fee"], ["Weekday", ""]]
    assert table_lines(rows, "Price list") == [
        "Price list - Plan: Weekend; Fee: 5,000",  # header repeated on a new page: skipped
        "Price list - Plan: Weekday",              # empty cells left out
    ]
    assert table_lines([["Only one column"], ["value"]]) == ["Only one column", "value"]


def test_markdown_pipe_table_becomes_row_lines():
    text = "Prices:\n\n| Space | Monthly | Hourly |\n|---|---|---|\n| Shared | **PKR 20,000** | PKR 400 |\n\nAfter."
    out = md_tables_to_rows(text)
    assert "Space: Shared; Monthly: PKR 20,000; Hourly: PKR 400" in out
    assert "|---|" not in out and "After." in out


def test_pdf_table_rows_keep_all_three_headers(workspace):
    doc = load_bytes("price-list.pdf", _pdf_with_table())
    assert "Plan: Weekend; Duration: 3 months; Fee: PKR 5,000" in doc.text
    assert "Plan: Weekday; Duration: 6 months; Fee: PKR 9,000" in doc.text
    assert "main branch" in doc.text  # text outside the table is kept


def test_pdf_falls_back_to_plain_text_without_layout_parser(workspace, monkeypatch):
    monkeypatch.setattr(loaders, "layout_backends", lambda: [])
    doc = load_bytes("price-list.pdf", _pdf_with_table())
    assert "Weekend" in doc.text and "Plan: Weekend" not in doc.text


def test_pdf_parser_failure_never_drops_the_document(workspace, monkeypatch):
    def broken(_data):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(loaders, "layout_backends", lambda: [("docling", broken)])
    assert "Weekend" in load_bytes("p.pdf", _pdf_with_table()).text


def test_plain_parser_setting_skips_layout(workspace, monkeypatch):
    called = []
    monkeypatch.setattr(loaders, "layout_backends", lambda: called.append(1) or [])
    load_bytes("p.pdf", _pdf_with_table(), pdf_parser="plain")
    assert not called


def test_parsed_pdf_is_cached_by_content(workspace, monkeypatch):
    calls = []

    def counting(data):
        calls.append(1)
        return "# Page 1\nPlan: A; Fee: 1"

    monkeypatch.setattr(loaders, "layout_backends", lambda: [("fake", counting)])
    pdf = _pdf_with_table()
    load_bytes("a.pdf", pdf)
    load_bytes("b.pdf", pdf)  # same bytes, other name: no re-parse
    assert len(calls) == 1


def test_html_data_table_names_columns_layout_table_does_not():
    html = ("<main><table><caption>Fees</caption><tr><th>Plan</th><th>Fee</th></tr>"
            "<tr><td>Weekend</td><td>5,000</td></tr></table>"
            "<table><tr><td><h2>Menu</h2><p>Layout table text here</p></td><td>x</td></tr>"
            "<tr><td>a</td><td>b</td></tr></table></main>")
    _, md = loaders.html_to_markdown(html)
    assert "Fees - Plan: Weekend; Fee: 5,000" in md
    assert "Layout table text here" in md and "Column 1:" not in md and "Menu:" not in md


def test_docx_table_rows_name_columns():
    import docx

    d = docx.Document()
    d.add_paragraph("Fees for 2026")
    t = d.add_table(rows=2, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Plan", "Fee"
    t.rows[1].cells[0].text, t.rows[1].cells[1].text = "Weekend", "5,000"
    buf = io.BytesIO()
    d.save(buf)
    assert "Plan: Weekend; Fee: 5,000" in load_bytes("fees.docx", buf.getvalue()).text


class _Lab:
    def __init__(self, v):
        self.value = v


class _Item:
    def __init__(self, label, text="", level=1, grid=None, caption=""):
        self.label, self.text, self.level, self._cap = _Lab(label), text, level, caption
        if grid is not None:
            self.data = type("D", (), {"grid": [[type("C", (), {"text": c})() for c in r] for r in grid]})()

    def caption_text(self, _doc):
        return self._cap


class _Doc:
    def __init__(self, items):
        self._items = items

    def iterate_items(self):
        return [(i, 0) for i in self._items]


def test_docling_output_keeps_headings_and_labels_table_rows():
    doc = _Doc([_Item("page_header", "ACME confidential"), _Item("title", "Price list"),
                _Item("section_header", "Programmes", level=1), _Item("text", "Taught at the main branch."),
                _Item("caption", "Table 1: Fees"),
                _Item("table", grid=[["Plan", "Fee"], ["Weekend", "5,000"]], caption="Table 1: Fees"),
                _Item("list_item", "Cash or card")])
    md = docling_to_markdown(doc)
    assert md.startswith("# Price list\n\n## Programmes")
    assert "Table 1: Fees - Plan: Weekend; Fee: 5,000" in md
    assert "confidential" not in md and md.count("Table 1: Fees") == 1 and "- Cash or card" in md


@pytest.mark.parametrize("name", ["docling", "pdfplumber"])
def test_layout_backends_are_listed_only_when_installed(name, monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == name else real(n, *a))
    assert name not in [n for n, _ in loaders.layout_backends()]

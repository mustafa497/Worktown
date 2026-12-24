"""Change 2: each kind of document is chunked its own way."""
import sqlite3

import numpy as np

from worktown.interfaces import Chunk, Document
from worktown.ingest.chunker import chunk_document, doc_type

FAQ = """# Help
## How do I book?
Online, with any card.
## Can I cancel?
Up to a day before.
## Is parking free?
Yes, for two hours.
## Our story
Founded in 2018."""

TABLE = "\n\n".join(f"Plan: P{i}; Duration: {i} months; Fee: Rs {i},000" for i in range(1, 8))

LIST = """# Our coaches
## Ali Khan
- Title: Head Coach
- Rating: 2400
## Sara Ahmed
- Title: Senior Coach
- Rating: 2200
## Omar Raza
- Title: Coach
- Rating: 2100"""


def test_types_are_detected_from_shape():
    assert doc_type(Document("help.md", "Help", FAQ, "md")) == "faq"
    assert doc_type(Document("prices.pdf", "Prices", TABLE, "pdf")) == "table"
    assert doc_type(Document("https://x.co/api/coaches", "Our coaches", LIST, "web")) == "list"
    rows = "\n\n".join(f"Fees > Weekend: Plan: P{i}, Duration: {i} months, Fee: PKR {i},000" for i in range(4))
    assert doc_type(Document("fees.docx", "Fees", rows, "docx")) == "table"  # loaders.table_sentences
    assert doc_type(Document("a.csv", "a", "Plan: A; Fee: 1", "csv")) == "table"
    assert doc_type(Document("about.md", "About", "# About\nWe teach chess since 2018.", "md")) == "text"


def test_client_override_wins_by_glob():
    doc = Document("docs/price-list.pdf", "Price list", "Some prose.", "pdf")
    assert doc_type(doc, {"price-list.pdf": "table"}) == "table"
    assert doc_type(doc, {"*/PRICE*": "faq"}) == "faq"  # case-insensitive, full path
    assert doc_type(doc, {"*faq*": "faq"}) == "text"


def test_faq_one_question_and_answer_per_chunk_even_on_web_pages():
    chunks = chunk_document(Document("https://x.co/help", "Help", FAQ, "web"), "t", kind="faq")
    qs = [c for c in chunks if c.heading.endswith("?")]
    assert len(qs) == 3  # short answers are not merged into one chunk as they are for web text
    assert qs[0].text.endswith("How do I book?\nOnline, with any card.")
    assert all(c.doc_type == "faq" for c in chunks)


def test_long_faq_answer_repeats_its_question_in_every_part():
    answer = " ".join(f"Sentence number {i} about refunds and exchanges." for i in range(40))
    text = f"## Can I get a refund?\n{answer}\n## Other?\nNo.\n## Third?\nYes."
    parts = [c for c in chunk_document(Document("f.md", "FAQ", text, "md"), "t", size=400, kind="faq")
             if c.heading == "Can I get a refund?"]
    assert len(parts) > 1
    assert all(p.text.split("\n", 1)[0].endswith("Can I get a refund?") for p in parts)
    assert all(len(p.text.split("\n", 1)[1]) <= 400 for p in parts)


def test_table_rows_grouped_but_never_across_tables():
    t1 = "\n\n".join(f"Plan: A{i}; Fee: {i}" for i in range(7))
    t2 = "\n\n".join(f"Room: R{i}; Seats: {i}" for i in range(3))
    text = f"# Prices\n{t1}\n\nMeeting rooms are booked at reception.\n\n{t2}"
    chunks = chunk_document(Document("p.pdf", "Prices", text, "pdf"), "t", kind="table")
    bodies = [c.text.split("\n", 1)[1] for c in chunks]
    assert bodies[0].count("Plan:") == 5 and bodies[1].count("Plan:") == 2  # max 5 rows per chunk
    assert not any("Plan:" in b and "Room:" in b for b in bodies)
    assert any(b == "Meeting rooms are booked at reception." for b in bodies)


def test_rows_under_different_labels_are_not_grouped():
    text = "\n\n".join([f"Fees > Weekend: Plan: A{i}, Fee: {i}" for i in range(2)]
                       + [f"Fees > Weekday: Plan: B{i}, Fee: {i}" for i in range(2)])
    bodies = [c.text.split("\n", 1)[1] for c in chunk_document(Document("p.pdf", "Prices", text, "pdf"), "t", kind="table")]
    assert [b.count("Plan:") for b in bodies] == [2, 2] and "Weekday" not in bodies[0]


def test_real_tables_from_the_loaders_are_recognised():
    from worktown.ingest.chunker import is_row_line
    from worktown.ingest.loaders import table_sentences

    grid = [["Plan", "Duration", "Fee"], ["Weekend", "3 months", "PKR 5,000"], ["Evening", "", "Rs. 900, paid monthly"]]
    for label in ("", "Price list > Academy"):
        assert all(is_row_line(r) for r in table_sentences(grid, 1, label))
    assert not is_row_line("Pages: 320")
    assert not is_row_line("We open at 9:30, close at 18:00, and answer calls all day.")
    assert not is_row_line("- Title: Head Coach, Rating: 2400")


def test_long_table_rows_are_one_chunk_each():
    rows = [f"Book: Title {i}; Author: " + "Someone Very Long " * 6 + f"; Price: Rs {i}00" for i in range(3)]
    chunks = chunk_document(Document("b.csv", "Books", "\n\n".join(rows), "csv"), "t")
    assert len(chunks) == 3


def test_list_one_item_per_chunk_with_all_fields():
    chunks = chunk_document(Document("https://x.co/api/coaches", "Our coaches", LIST, "web"), "t",
                            company="Acme Chess")
    assert [c.heading for c in chunks] == ["Ali Khan", "Sara Ahmed", "Omar Raza"]
    assert "Title: Head Coach" in chunks[0].text and "Rating: 2400" in chunks[0].text
    assert chunks[0].text.startswith("Acme Chess - Our coaches > Ali Khan")


def test_text_chunking_unchanged():
    text = "# Plans\n## Hot desk\nRs 18,000 a month.\n## Day pass\nRs 1,500 a day."
    a = chunk_document(Document("p.md", "Plans", text, "md"), "t")
    assert [c.doc_type for c in a] == ["text", "text"] and [c.heading for c in a] == ["Hot desk", "Day pass"]


def test_doc_type_is_stored_and_old_databases_migrate(tmp_path):
    from worktown.store import SqliteStore

    path = tmp_path / "old.db"
    con = sqlite3.connect(path)  # a chunks table from before doc_type existed
    con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, source TEXT NOT NULL,"
                " title TEXT NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL, ordinal INTEGER NOT NULL,"
                " content_hash TEXT NOT NULL, vector BLOB NOT NULL, created_at REAL NOT NULL,"
                " UNIQUE(tenant_id, content_hash))")
    con.commit()
    con.close()
    store = SqliteStore(path)
    store.upsert("t", [Chunk("t", "s", "T", "h", "T > h\nfaq text", 0, "abc", doc_type="faq")],
                 np.ones((1, 4), dtype=np.float32))
    hit = store.keyword_search("t", "faq text", 5)[0][0]
    assert hit.doc_type == "faq"


def test_ingest_records_doc_type_and_reindexes_on_override(workspace, store, embedder):
    from worktown.config import load_client, save_client
    from worktown.ingest.pipeline import run_ingest

    cfg = load_client("demo")
    events = list(run_ingest(cfg, store=store, embedder=embedder))
    kinds = {e["source"]: e["doc_type"] for e in events if e["stage"] == "chunk"}
    assert kinds["faq.md"] == "faq"
    cfg.doc_types = {"faq.md": "text"}
    save_client(cfg)
    again = list(run_ingest(load_client("demo"), store=store, embedder=embedder))
    rechunked = [e["source"] for e in again if e["stage"] == "chunk"]
    assert rechunked == ["faq.md"]  # only the doc whose type changed

import numpy as np

from worktown.config import load_client, new_client
from worktown.ingest.chunker import chunk_document
from worktown.ingest.loaders import html_to_markdown, load_bytes
from worktown.ingest.pipeline import run_ingest
from worktown.interfaces import Chunk, Document
from worktown.retrieval import retrieve


def test_chunker_keeps_headings_and_size():
    text = "# Pricing\n\n" + ("Hot desk is Rs 18,000 per month. " * 60) + "\n\n# Hours\n\nOpen 9 to 9."
    chunks = chunk_document(Document("p.md", "p", text, "md"), "t", size=400, overlap=50)
    assert len(chunks) > 2
    assert all(len(c.text) < 520 for c in chunks)  # size + title/heading prefix
    assert chunks[-1].heading == "Hours"
    assert len({c.content_hash for c in chunks}) == len(chunks)


def test_html_extraction_drops_chrome():
    html = ("<html><head><title>Plans</title><script>evil()</script></head><body><nav>Menu</nav>"
            "<main><h2>Day pass</h2><p>Rs 1,500 for one day.</p></main><footer>(c)</footer></body></html>")
    title, md = html_to_markdown(html)
    assert title == "Plans"
    assert "## Day pass" in md and "Rs 1,500" in md
    assert "Menu" not in md and "evil" not in md


def test_csv_rows_become_paragraphs():
    doc = load_bytes("prices.csv", b"plan,price\nHot desk,18000\nDay pass,1500\n")
    assert "plan: Hot desk; price: 18000" in doc.text


def test_ingest_is_incremental(demo, store, embedder):
    before = store.stats("demo")
    assert before["sources"] == 4 and before["chunks"] > 4
    events = list(run_ingest(demo, store=store, embedder=embedder))
    assert all(e["stage"] != "index" for e in events)  # nothing re-embedded
    assert sum(1 for e in events if e.get("reason") == "unchanged") == 4
    # Editing one doc re-indexes only that doc.
    p = demo.docs_dir / "faq.md"
    p.write_text(p.read_text(encoding="utf-8") + "\n\n## Wifi\nThe wifi password is at reception.\n",
                 encoding="utf-8")
    events = list(run_ingest(demo, store=store, embedder=embedder))
    assert [e["source"] for e in events if e["stage"] == "index"] == ["faq.md"]
    # Deleting a file removes its chunks.
    p.unlink()
    list(run_ingest(demo, store=store, embedder=embedder))
    assert "faq.md" not in {s["source"] for s in store.sources("demo")}


def test_unreadable_and_duplicate_docs_are_flagged(demo, store, embedder):
    (demo.docs_dir / "empty.txt").write_text("hi", encoding="utf-8")
    (demo.docs_dir / "copy.md").write_bytes((demo.docs_dir / "faq.md").read_bytes())
    events = list(run_ingest(demo, store=store, embedder=embedder))
    warnings = events[-1]["warnings"]
    assert any("empty.txt" in w for w in warnings)
    assert any("duplicates" in w for w in warnings)


def test_hybrid_retrieval_finds_pricing(demo, store, embedder):
    hits = retrieve(demo, "how much is a hot desk", store=store, embedder=embedder)
    assert hits and "membership-and-pricing" in hits[0].chunk.source
    assert hits[0].keyword_rank is not None


def test_tenant_isolation(demo, store, embedder):
    other = new_client("other-co", "Other Co")
    (other.docs_dir / "secret.md").write_text("# Secret\nThe hot desk costs Rs 99,999 at Other Co.",
                                              encoding="utf-8")
    list(run_ingest(load_client("other-co"), store=store, embedder=embedder))
    for h in retrieve(demo, "hot desk price", store=store, embedder=embedder, top_k=20):
        assert h.chunk.tenant_id == "demo"
        assert "99,999" not in h.chunk.text
    assert store.keyword_search("demo", "Secret Other", 50) == [] or all(
        c.tenant_id == "demo" for c, _ in store.keyword_search("demo", "Secret Other", 50))


def test_fts_query_is_injection_safe(demo, store):
    # FTS5 syntax characters must not raise.
    store.keyword_search("demo", 'desk" OR tenant_id:* NEAR(', 5)


def test_store_swap_contract(store):
    """Any VectorStore must honour tenant scoping and ranking order."""
    c = [Chunk("t1", "a", "A", "", "alpha beta", 0, "h1"), Chunk("t1", "b", "B", "", "gamma", 1, "h2")]
    v = np.eye(2, 384, dtype=np.float32)
    assert store.upsert("t1", c, v) == 2
    assert store.upsert("t1", c, v) == 0  # idempotent
    res = store.vector_search("t1", v[1], 2)
    assert res[0][0].source == "b"
    assert store.vector_search("t2", v[1], 2) == []


class _FakeReranker:
    """Scores one chosen chunk 0.99, everything else 0.0001."""

    def __init__(self, text):
        self.text = text

    def scores(self, query, texts):
        return [0.99 if t == self.text else 0.0001 for t in texts]


def test_reranker_reorders_hits_and_records_relevance(demo, store, embedder):
    q = "What does a dedicated desk cost?"
    base = retrieve(demo, q, store=store, embedder=embedder, top_k=12, reranker=None)
    assert all(h.rerank_score is None for h in base) and len(base) > 1
    last = base[-1].chunk.text  # the weakest hybrid candidate...
    ranked = retrieve(demo, q, store=store, embedder=embedder, top_k=12, reranker=_FakeReranker(last))
    assert ranked[0].chunk.text == last and ranked[0].rerank_score == 0.99  # ...is first after reranking
    assert [h.rerank_score for h in ranked] == sorted((h.rerank_score for h in ranked), reverse=True)


def test_chunk_names_the_company_when_its_title_does_not():
    # A coach list from the site's API or an uploaded PDF has no company name in its title;
    # "who are your coaches?" is searched with the name, so without it these ranked last.
    doc = Document("json-coaches.md", "Our coaches", "## NM Shahzeb Khan\nHead coach since 2018.", "md")
    assert chunk_document(doc, "t", company="Karpov Chess Academy")[0].text.startswith(
        "Karpov Chess Academy - Our coaches > NM Shahzeb Khan")
    page = Document("https://k.co/about", "About Karpov Chess Academy", "## Mission\nWe teach chess.", "web")
    assert chunk_document(page, "t", company="Karpov Chess Academy")[0].text.startswith(
        "About Karpov Chess Academy > Mission")  # already named: unchanged


def test_interleave_takes_the_best_of_both_searches():
    from worktown.interfaces import Hit
    from worktown.retrieval import _interleave

    def hit(x):
        return Hit(chunk=Chunk(tenant_id="t", source=x, title="", heading="", text=x, ordinal=0,
                               content_hash=x), score=0.0)
    a, b = [hit("a1"), hit("same"), hit("a3")], [hit("b1"), hit("same"), hit("b3")]
    assert [h.chunk.content_hash for h in _interleave(a, b, 5)] == ["a1", "b1", "same", "a3", "b3"]


def test_block_repeated_on_every_page_takes_one_search_slot(workspace, store, embedder):
    cfg = new_client("rep", "Rep Co")
    cta = "## Ready to start?\nJoin hundreds of students who discovered the joy of chess with us."
    for i in range(4):
        (cfg.docs_dir / f"page{i}.md").write_text(
            f"# Page {i}\n\n## Topic {i}\nDetails about topic number {i} here.\n\n{cta}", encoding="utf-8")
    list(run_ingest(cfg, store=store, embedder=embedder))
    hits = retrieve(cfg, "join hundreds of students joy of chess", store=store, embedder=embedder, top_k=6)
    assert sum("Join hundreds" in h.chunk.text for h in hits) == 1

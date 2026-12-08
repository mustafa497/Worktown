"""Regressions found while testing a real scraped client (workhall.co) on Windows."""
from pathlib import Path

from worktown.channels.twilio_whatsapp import whatsapp_address
from worktown.evals import EvalReport
from worktown.ingest.loaders import load_path


def test_scraped_page_with_windows_line_endings_keeps_clean_url(tmp_path: Path):
    page = tmp_path / "web" / "home.md"
    page.parent.mkdir()
    page.write_bytes(b"<!-- source: https://example.com/plans -->\r\n# Plans\r\n\r\nHot desk Rs 18,000.\r\n")
    doc = load_path(page, tmp_path)
    assert doc.source == "https://example.com/plans"
    assert doc.kind == "web"
    assert doc.title == "Plans"


def test_whatsapp_address_normalises_local_and_international_numbers(monkeypatch):
    monkeypatch.delenv("WORKTOWN_DEFAULT_COUNTRY_CODE", raising=False)
    assert whatsapp_address("03313929635") == "whatsapp:+923313929635"
    assert whatsapp_address("+92 331-3929635") == "whatsapp:+923313929635"
    assert whatsapp_address("00923313929635") == "whatsapp:+923313929635"
    assert whatsapp_address("whatsapp:+14155238886") == "whatsapp:+14155238886"
    assert whatsapp_address("14155238886") == "whatsapp:+14155238886"
    monkeypatch.setenv("WORKTOWN_DEFAULT_COUNTRY_CODE", "+971")
    assert whatsapp_address("0501234567") == "whatsapp:+971501234567"


def test_eval_report_with_no_cases_says_so_instead_of_fail(demo):
    rep = EvalReport(client_id="x", n=0, hit_at_k=None, mrr=None, refusal_accuracy=None,
                     key_fact_recall=None, p50_ms=0, p95_ms=0, cost_usd=0.0, passed=False)
    md = rep.markdown(demo)
    assert "NO TEST QUESTIONS" in md
    assert "FAIL" not in md


def test_tiny_website_sections_are_merged_without_losing_text():
    # A scraped page: every styled line became a heading, each with a few words under it.
    text = "\n\n".join(f"## Feature {i}\nShort line about feature {i}." for i in range(20))
    from worktown.ingest.chunker import chunk_document
    from worktown.interfaces import Document

    chunks = chunk_document(Document("https://x.co/", "Home", text, "web"), "t", size=900, overlap=150)
    assert len(chunks) <= 3  # was 20 near-empty chunks
    assert all(len(c.text) < 1100 for c in chunks)
    joined = "\n".join(c.text for c in chunks)
    assert all(f"feature {i}." in joined for i in range(20))  # nothing dropped
    assert chunks[0].heading == "Feature 0"


def test_changing_chunk_size_reindexes_unchanged_docs(demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest

    events = list(run_ingest(demo, store=store, embedder=embedder))
    assert all(e["stage"] != "index" for e in events)  # same settings: nothing re-embedded
    demo.retrieval.chunk_size = 400
    events = list(run_ingest(demo, store=store, embedder=embedder))
    assert sum(1 for e in events if e["stage"] == "index") == 4  # new size: all docs re-chunked


class _StubJudge:
    model = "stub-judge"

    def __init__(self, fail: bool = False):
        self.fail, self.knowledge = fail, []

    def judge(self, *, question, reply, knowledge):
        from worktown.judge import Judgement

        if self.fail:
            raise RuntimeError("judge offline")
        self.knowledge.append(knowledge)
        return Judgement(score=0.5, claims=2, unsupported=["we have a rooftop pool"], cost_usd=0.001)


def _one_case(cfg, **case):
    import json

    cfg.evals_path.write_text(json.dumps({"question": "How much is a hot desk per month?", **case}) + "\n",
                              encoding="utf-8")


def test_ai_judge_score_gates_the_eval(demo, store, embedder):
    from worktown.evals import run_evals
    from worktown.harness.llm import FakeLLM

    _one_case(demo, expected_sources=["membership-and-pricing"], should_refuse=False)
    j = _StubJudge()
    rep = run_evals(demo, store=store, llm=FakeLLM(), embedder=embedder, judge=j)
    assert rep.judge_faithfulness == 0.5 and rep.judge_model == "stub-judge"
    assert rep.judge_cost_usd > 0 and not rep.passed
    assert any("rooftop pool" in f["why"] for f in rep.failures)
    assert "Company: Hive Commons" in j.knowledge[0] and "18,000" in j.knowledge[0]  # profile + sources
    assert "faithfulness (AI judge, stub-judge) | 0.50" in rep.markdown(demo)


def test_ai_judge_error_fails_closed(demo, store, embedder):
    from worktown.evals import run_evals
    from worktown.harness.llm import FakeLLM

    _one_case(demo, should_refuse=False)
    rep = run_evals(demo, store=store, llm=FakeLLM(), embedder=embedder, judge=_StubJudge(fail=True))
    assert rep.judge_faithfulness == 0.0 and not rep.passed
    assert any("judge error" in f["why"] for f in rep.failures)


def test_must_not_say_fails_and_null_refusal_is_not_scored(demo, store, embedder):
    from worktown.evals import run_evals
    from worktown.harness.llm import FakeLLM

    # FakeLLM quotes the pricing sentence, so "18,000" appears in the reply.
    _one_case(demo, must_not_say=["18,000"], should_refuse=None)
    rep = run_evals(demo, store=store, llm=FakeLLM(), embedder=embedder, judge=None)
    assert rep.forbidden_hits == 1 and not rep.passed
    assert rep.refusal_accuracy is None  # should_refuse: null = either outcome is fine
    assert "offline: no judge" in rep.markdown(demo)


def test_uploaded_doc_keeps_every_author_heading():
    # Code review: the title must not swallow the first section, and short real answers keep
    # their own heading in uploaded docs (merging is for scraped pages only).
    from worktown.ingest.chunker import chunk_document
    from worktown.interfaces import Document

    text = ("# FAQ\n\n## Can I take a tour?\nYes.\n\n## How do I pay?\n"
            + "Bank transfer, card or JazzCash. " * 4 + "\n\n## Wifi\nThe wifi password is at reception.")
    chunks = chunk_document(Document("faq.md", "FAQ", text, "md"), "t")
    assert [c.heading for c in chunks] == ["Can I take a tour?", "How do I pay?", "Wifi"]
    assert chunks[0].text.count("FAQ") == 1  # title heading not repeated as body text


def test_empty_heading_is_carried_into_the_next_section_not_dropped():
    from worktown.ingest.chunker import chunk_document
    from worktown.interfaces import Document

    text = "# Plans\n\n# locations\n\n## Karachi\nOld Palace Cinema Building and PECHS Block 6, Karachi."
    chunks = chunk_document(Document("p.md", "Plans", text, "md"), "t")
    assert len(chunks) == 1 and chunks[0].heading == "Karachi" and "locations" in chunks[0].text


def test_changing_embedder_reindexes(demo, store, embedder):
    from worktown.embed import HashEmbedder
    from worktown.ingest.pipeline import run_ingest

    events = list(run_ingest(demo, store=store, embedder=HashEmbedder(dim=256)))
    assert sum(1 for e in events if e["stage"] == "index") == 4  # new model: no mixed vectors


def test_duplicate_doc_loses_its_old_chunks(demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest

    # "aaa-copy.md" sorts first, so faq.md becomes the skipped duplicate.
    (demo.docs_dir / "aaa-copy.md").write_bytes((demo.docs_dir / "faq.md").read_bytes())
    list(run_ingest(demo, store=store, embedder=embedder))
    sources = {s["source"] for s in store.sources("demo")}
    assert ("faq.md" in sources) != ("aaa-copy.md" in sources)  # only one copy stays searchable


def test_country_code_without_plus(monkeypatch):
    monkeypatch.setenv("WORKTOWN_DEFAULT_COUNTRY_CODE", "971")
    assert whatsapp_address("0501234567") == "whatsapp:+971501234567"


def test_must_not_say_matches_whole_words_only():
    from worktown.evals import says

    handoff = "Someone will get back to you during business hours (Mon-Sat 9am-6pm PKT)."
    assert not says(handoff, "Rs")  # "rs" inside "hours" is not a price
    assert says("A hot desk is Rs 18,000.", "Rs")
    assert says("Use code hive100 now", "HIVE100") and says("get 100% off", "100%")
    assert not says("1100% sure", "100%")


def test_bare_item_headings_stay_under_their_own_section():
    # karpov-chess-club home page: cards that show only a name are headings with no text.
    # Carried into the next section, four students were listed as "Our Expert Coaches".
    from worktown.ingest.chunker import chunk_document
    from worktown.interfaces import Document

    text = ("# Academy\n\n## Our Top Students\nCelebrating our brightest chess talents\n"
            "### Haroon Khan\n### Hadi Ali\n"
            "## Our Expert Coaches\nLearn from the best certified trainers with proven records\n"
            "### NM Shahzeb Khan\n### Daniyal Ahsan\n"
            "## Why Choose Us?\nWe combine traditional chess wisdom with modern teaching methods.")
    chunks = chunk_document(Document("https://x.co/", "Academy", text, "web"), "t", size=900)
    students = next(c for c in chunks if c.heading == "Our Top Students")
    coaches = next(c for c in chunks if c.heading == "Our Expert Coaches")
    assert "Haroon Khan" in students.text and "Hadi Ali" in students.text
    assert "Haroon" not in coaches.text and "Shahzeb" in coaches.text and "Daniyal" in coaches.text


def test_chunk_text_starts_with_its_heading_path():
    # A "Features:" list must say whose features they are.
    from worktown.ingest.chunker import chunk_document
    from worktown.interfaces import Document

    text = ("# Our Services\nPrograms for every age.\n## On-Site Training\nThe most immersive environment.\n"
            "### Features:\n- Free monthly tournaments for enrolled students\n- Extended stay at no extra charge")
    chunks = chunk_document(Document("s.md", "Academy", text, "md"), "t")
    feats = next(c for c in chunks if c.heading == "Features:")
    assert feats.text.splitlines()[0] == "Academy > Our Services > On-Site Training > Features:"


def test_small_section_is_not_folded_into_the_next_topic():
    from worktown.ingest.chunker import chunk_document
    from worktown.interfaces import Document

    text = ("## Our Numbers\nYears of excellence in chess education, measured by our students' success\n"
            "### Active Students\nCurrently enrolled and learning\n"
            "### FIDE Ratings Achieved\nStudents who earned official chess ratings\n"
            "## Our Top Students\nCelebrating the achievements of our brightest chess talents today")
    chunks = chunk_document(Document("https://x.co/", "Academy", text, "web"), "t", size=900)
    assert "FIDE" not in next(c for c in chunks if c.heading == "Our Top Students").text
    assert any(c.heading == "Our Numbers" and "FIDE Ratings Achieved" in c.text for c in chunks)


def test_placeholder_text_is_dropped():
    from worktown.ingest.loaders import clean_text

    t = clean_text("### NM Shahzeb Khan\nLorem ipsum dolor sit amet consectetur adipiscing elit.\n### Daniyal")
    assert "Lorem" not in t and "Shahzeb" in t and "Daniyal" in t


def test_long_chunks_are_embedded_whole_not_cut_at_the_model_limit():
    # The embedding model reads ~128 tokens; a 900-char chunk's second half was invisible.
    from worktown.embed import windows

    text = "Acme > Returns\n" + "Sentence about returns policy here. " * 25
    ws = windows(text)
    assert len(ws) > 1 and all(w.startswith("Acme > Returns\n") for w in ws)
    assert ws[-1].rstrip().endswith("here.")  # the end of the chunk is covered
    assert windows("Acme > Hours\nOpen daily 10 to 8.") == ["Acme > Hours\nOpen daily 10 to 8."]


def test_overlap_starts_at_a_sentence_not_mid_word():
    from worktown.ingest.chunker import _overlap_tail

    buf = "First idea is here. The race to control the future is on. Final short line."
    assert _overlap_tail(buf, 60) == "The race to control the future is on. Final short line."
    assert _overlap_tail("one very long sentence " * 20, 50) == ""  # nothing whole fits: no overlap

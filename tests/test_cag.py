"""CAG + RAG: pinned docs in the cached prompt, RAG for the rest.

Most tests here describe tiered mode (pins + catalog + RAG). The demo corpus is ~900 tokens,
so "auto" would put all of it in the cache (full mode); those tests set mode="tiered".
Full mode and the shelves are covered in test_shelves.py."""
from worktown.cag import load_cached_knowledge, suggest_pins
from worktown.harness.harness import run_turn
from worktown.harness.llm import FakeLLM
from worktown.harness.prompts import system_prompt
from worktown.ingest.pipeline import run_ingest


def test_pinned_docs_are_cached_in_priority_order(demo):
    demo.cag.mode = "tiered"
    ck = load_cached_knowledge(demo)
    assert ck.sources == ["faq.md", "membership-and-pricing.md"]
    assert "JazzCash" in ck.text and "18,000" in ck.text
    assert "Clifton" not in ck.text  # branches doc is RAG-only
    sp = system_prompt(demo, ck)
    assert sp.index("<cached_knowledge>") > sp.index("How you answer")  # rules first, docs after


def test_system_prompt_is_stable_for_caching(demo):
    # Byte-identical across turns, otherwise the prompt cache never hits.
    assert system_prompt(demo, load_cached_knowledge(demo)) == system_prompt(demo, load_cached_knowledge(demo))


def test_token_cap_drops_lowest_priority_with_warning(demo):
    faq_tokens = len((demo.docs_dir / "faq.md").read_text(encoding="utf-8")) // 4
    demo.cag.mode = "tiered"
    demo.cag.max_tokens = faq_tokens + 60  # fits faq.md (+ wrapper tag) but not pricing too
    ck = load_cached_knowledge(demo)
    assert ck.sources == ["faq.md"]
    assert ck.dropped == ["membership-and-pricing.md"]
    assert any("cap" in w for w in ck.warnings)


def test_cag_disabled_means_pure_rag(demo, store, embedder):
    demo.cag.enabled = False
    r = run_turn(demo, "Can I pay with JazzCash?", store=store, embedder=embedder, llm=FakeLLM())
    assert r.route == "rag" and r.cached_sources == []


def test_cached_answer_route_and_trace(demo, store, embedder):
    demo.cag.mode = "tiered"
    r = run_turn(demo, "Can I pay with JazzCash?", store=store, embedder=embedder, llm=FakeLLM())
    assert r.outcome == "answered", (r.outcome, r.reason)
    assert "JazzCash" in r.reply
    assert r.cached_sources == ["faq.md", "membership-and-pricing.md"]
    cached_rows = [s for s in r.sources if s["cached"]]
    assert cached_rows and any(s["used"] for s in cached_rows)
    assert all(s["source"] not in r.cached_sources for s in r.sources if not s["cached"])


def test_rag_still_answers_unpinned_docs(demo, store, embedder):
    r = run_turn(demo, "Where is the Gulshan branch, which block?", store=store, embedder=embedder,
                 llm=FakeLLM())
    assert r.route == "cag+rag"
    assert any(s["source"] == "branches-and-timings.md" for s in r.sources if not s["cached"])


def test_build_reports_cag(demo, store, embedder):
    demo.cag.mode = "tiered"
    events = list(run_ingest(demo, store=store, embedder=embedder))
    cag = next(e for e in events if e["stage"] == "cag")
    assert cag["sources"] == ["faq.md", "membership-and-pricing.md"] and cag["tokens"] > 0
    assert any(p["cached"] for p in events[-1]["points"])


class _MustNotCall:
    def answer(self, **kw):
        raise AssertionError("the model must not be called for this question")


def test_pinned_word_overlap_bypasses_floor_but_stopwords_do_not(demo, store, embedder):
    demo.handoff.min_retrieval_score = 0.99  # force the floor; only the CAG check can pass it
    # Only stopwords + unknown words shared with the pinned docs: stays below the floor, no model call.
    r = run_turn(demo, "What is the capital of France?", store=store, embedder=embedder, llm=_MustNotCall())
    assert r.outcome == "handoff_low_retrieval"
    # A meaningful word from a pinned doc ("JazzCash" is in faq.md): the model gets to answer.
    r = run_turn(demo, "Can I pay with JazzCash?", store=store, embedder=embedder, llm=FakeLLM(),
                 user_ref="jc")
    assert r.outcome == "answered" and "JazzCash" in r.reply


def test_keyword_search_ignores_stopwords(demo, store):
    assert store.keyword_search("demo", "what is the and of", 10) == []
    assert store.keyword_search("demo", "what about jazzcash", 10)


def test_suggest_pins_from_traces(demo, store, embedder):
    demo.cag.enabled = False  # observe raw RAG usage first
    for q in ["Where is the Clifton branch?", "Is DHA open on Sunday?", "Gulshan parking?"]:
        run_turn(demo, q, store=store, embedder=embedder, llm=FakeLLM(), user_ref=q)
    top = suggest_pins(store, "demo")
    assert top and top[0]["source"] == "branches-and-timings.md"


def test_key_pages_are_auto_pinned_when_patterns_match_nothing(demo):
    demo.cag.mode = "tiered"
    demo.cag.pinned = ["no-such-file*"]
    ck = load_cached_knowledge(demo)
    assert ck.sources, "with nothing matching, key pages (faq, timings...) must be pinned"
    assert any("auto-pinned" in w for w in ck.warnings)


def test_auto_pin_takes_what_the_company_offers_not_its_legal_terms(workspace):
    from worktown.config import new_client

    cfg = new_client("offers", "Offers Co")
    cfg.cag.mode = "tiered"
    web = cfg.docs_dir / "web"
    web.mkdir(parents=True)
    (web / "services-1.md").write_text(
        "<!-- source: https://o.co/services -->\n# Our Services\nChess lessons for kids and adults.", encoding="utf-8")
    (web / "policies-terms-of-service-2.md").write_text(
        "<!-- source: https://o.co/policies/terms-of-service -->\n# Terms of Service\nLong legal text.",
        encoding="utf-8")
    ck = load_cached_knowledge(cfg)
    assert "https://o.co/services" in ck.sources
    assert "https://o.co/policies/terms-of-service" not in ck.sources

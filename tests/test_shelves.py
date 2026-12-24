"""Progressive disclosure: the four shelves, full vs tiered mode, opening a catalog document."""
from worktown.cag import load_cached_knowledge, open_documents
from worktown.harness.harness import run_turn
from worktown.harness.llm import FakeLLM, cost_usd
from worktown.harness.prompts import system_prompt
from worktown.interfaces import LLMResult


class Script:
    """Returns the given results in order and records what it was sent."""

    def __init__(self, *results: LLMResult):
        self.results = list(results)
        self.calls: list[dict] = []

    def answer(self, **kw):
        self.calls.append(kw)
        return self.results[min(len(self.calls), len(self.results)) - 1]


def _ok(text: str, used=(1,)) -> LLMResult:
    return LLMResult(answer=text, answerable=True, confidence=0.9, used_sources=list(used),
                     model="claude-sonnet-5-5", input_tokens=500, output_tokens=40)


def _wants(*ids: str) -> LLMResult:
    return LLMResult(answer="", answerable=False, confidence=0.0, open_documents=list(ids),
                     model="claude-sonnet-5-5", input_tokens=500, output_tokens=10)


# ---------------------------------------------------------------- choosing the mode

def test_small_business_gets_its_whole_corpus_cached(demo):
    ck = load_cached_knowledge(demo)  # demo: 4 docs, ~900 tokens
    assert ck.mode == "full"
    assert len(ck.sources) == 4 and not ck.catalog and not ck.library
    assert "Bukhari Commercial" in ck.text  # branches doc: never pinned, still cached
    assert ck.sources[0] == "faq.md"  # pinned docs lead (start of a long prompt reads best)
    sp = system_prompt(demo, ck)
    assert "all of Hive Commons (demo)'s documents" in sp and "<library>" not in sp


def test_large_business_gets_pins_plus_a_catalog(demo):
    demo.cag.full_max_tokens = 100  # pretend the corpus is big
    ck = load_cached_knowledge(demo)
    assert ck.mode == "tiered"
    assert "faq.md" in ck.sources and "Bukhari Commercial" not in ck.text
    # Every uncached document is one catalog line: id, title, source, size, headings.
    assert set(ck.library) == {d.id for d in ck.library.values()}
    branches = next(d for d in ck.library.values() if d.source == "branches-and-timings.md")
    line = next(s for s in ck.catalog.splitlines() if s.startswith(f"[{branches.id}]"))
    assert "DHA Phase 6 branch" in line and "Gulshan branch" in line
    sp = system_prompt(demo, ck)
    assert sp.index("\n<library>\n") < sp.index("\n<cached_knowledge>\n")
    assert "open_documents" in sp
    # Catalog words count as "visible to the model" for the confidence gate.
    assert "bukhari" not in ck.terms and "gulshan" in ck.terms


def test_tiered_system_prompt_is_byte_stable(demo):
    demo.cag.mode = "tiered"
    a = system_prompt(demo, load_cached_knowledge(demo))
    b = system_prompt(demo, load_cached_knowledge(demo))
    assert a == b  # otherwise the prompt cache never hits


def test_catalog_cap_shortens_then_leaves_documents_to_search(demo):
    demo.cag.mode = "tiered"
    demo.cag.pinned = []  # nothing pinned: all 4 documents go to the catalog
    demo.cag.catalog_max_tokens = 40  # ~160 chars: not even every title fits
    ck = load_cached_knowledge(demo)
    assert "reachable through search only" in ck.catalog
    assert 0 < len(ck.library) < 4


def test_open_ids_are_limited_to_the_catalog(demo):
    demo.cag.mode = "tiered"
    ck = load_cached_knowledge(demo)
    some = next(iter(ck.library))
    got = open_documents(ck, ["../../.env", "faq.md", "d999", some, some.upper(), f"[{some}]"], "q", 6000)
    assert [d.id for d, _ in got] == [some]  # unknown ids ignored, repeats collapsed


def test_long_document_sends_its_best_paragraphs(demo):
    demo.cag.mode = "tiered"
    ck = load_cached_knowledge(demo)
    doc = next(d for d in ck.library.values() if d.source == "branches-and-timings.md")
    doc.text = doc.text + "\n\n" + "\n\n".join(f"Filler paragraph {i} about nothing much." for i in range(400))
    [(_, text)] = open_documents(ck, [doc.id], "Gulshan branch timings", max_tokens=120)
    assert len(text) <= 120 * 4 + 200
    assert text.startswith("# Branches and timings") and "Gulshan-e-Iqbal" in text and "[...]" in text


# ---------------------------------------------------------------- turns

def test_full_mode_repeats_the_best_passages_beside_the_question(demo, store, embedder):
    llm = Script(_ok("The Gulshan branch is open Monday to Saturday, 9am to 8pm."))
    r = run_turn(demo, "What are the Gulshan branch timings?", store=store, embedder=embedder, llm=llm)
    assert r.outcome == "answered", (r.outcome, r.reason)
    assert r.mode == "full" and r.route.startswith("cag+rag")
    sent = llm.calls[0]
    assert "Gulshan-e-Iqbal" in sent["system"]  # whole corpus cached
    assert "also appear in <cached_knowledge>" in sent["context"]  # focus passages, flagged
    assert sent["context"].count("<source n=") <= 3
    assert sent["cache_ttl"] == "1h"


def test_tiered_mode_opens_a_catalog_document_on_request(demo, store, embedder, monkeypatch):
    demo.cag.mode = "tiered"
    ck = load_cached_knowledge(demo)
    branches = next(d for d in ck.library.values() if d.source == "branches-and-timings.md")
    # Search finds nothing useful here, so only shelf 4 can answer.
    import worktown.harness.harness as H
    real = H.retrieve
    monkeypatch.setattr(H, "retrieve", lambda *a, **k: [h for h in real(*a, **k)
                                                        if h.chunk.source != branches.source])
    demo.handoff.min_retrieval_score = 0.0
    llm = Script(_wants(branches.id), _ok("The DHA Phase 6 branch is open every day, 8am to 10pm.", used=(9,)))
    r = run_turn(demo, "When does the DHA Phase 6 branch open?", store=store, embedder=embedder, llm=llm)
    assert len(llm.calls) == 2
    assert 'opened="true"' not in llm.calls[0]["context"]
    assert 'opened="true"' in llm.calls[1]["context"] and "Bukhari Commercial" in llm.calls[1]["context"]
    assert llm.calls[0]["system"] == llm.calls[1]["system"]  # same cached prefix
    assert r.outcome == "answered", (r.outcome, r.reason)  # 8/10 grounded by the opened text
    assert r.route.endswith("+open") and r.opened == ["branches-and-timings.md"]
    assert any(s["heading"] == "(opened document)" for s in r.sources)


def test_catalog_words_get_a_question_to_the_model_when_search_ranks_other_pages(
        demo, store, embedder, monkeypatch):
    """Search always returns something; here it ranks other pages first and the reranker finds
    nothing relevant (0.0001). A question naming a catalog document still reaches the model,
    because catalog lines count as words the model can see, and the model opens that document.
    (liberty-books on Sonnet: "Do you sell Quran Kareem?" with search blind to that page.)"""
    import worktown.harness.harness as H
    import worktown.rerank as rr

    class Off:
        def scores(self, q, texts):
            return [0.0001] * len(texts)

    monkeypatch.setattr(rr, "get_reranker", lambda: Off())
    real = H.retrieve
    monkeypatch.setattr(H, "retrieve", lambda *a, **k: [h for h in real(*a, **k)
                                                        if h.chunk.source != "branches-and-timings.md"])
    demo.cag.mode = "tiered"
    ck = load_cached_knowledge(demo)
    branches = next(d for d in ck.library.values() if d.source == "branches-and-timings.md")
    llm = Script(_wants(branches.id), _ok("The Gulshan branch is open Monday to Saturday, 9am to 8pm."))
    r = run_turn(demo, "Gulshan branch timings?", store=store, embedder=embedder, llm=llm)
    assert r.outcome == "answered" and r.opened == ["branches-and-timings.md"], (r.outcome, r.reason)
    assert 'opened="true"' in llm.calls[1]["context"]
    # English with the reranker seeing nothing: one shared word is not enough, and an unrelated
    # question never reaches the model.
    for q in ("What about Gulshan?", "What is the capital of France?"):
        llm = Script(_ok("x"))
        r = run_turn(demo, q, store=store, embedder=embedder, llm=llm, user_ref=q)
        assert r.outcome == "handoff_low_retrieval" and not llm.calls, q


def test_open_rule_is_in_the_prompt_even_with_nothing_pinned(demo):
    demo.cag.mode = "tiered"
    demo.cag.pinned = []  # shelf 1 empty: CachedKnowledge is falsy, the catalog is not
    ck = load_cached_knowledge(demo)
    assert not ck and len(ck.library) == 4
    sp = system_prompt(demo, ck)
    assert "\n<library>\n" in sp and "open_documents" in sp


def test_full_mode_that_cannot_fit_every_document_runs_tiered(demo):
    corpus = load_cached_knowledge(demo).corpus_tokens
    # Under the threshold as raw text, over it once each document's <cached_document> wrapper
    # is counted: "full" would promise documents the model does not have.
    demo.cag.full_max_tokens = corpus + 5
    ck = load_cached_knowledge(demo)
    assert ck.dropped and ck.mode == "tiered"
    assert {d.source for d in ck.library.values()} == set(ck.dropped)
    assert any("running tiered" in w for w in ck.warnings)
    assert "open_documents" in system_prompt(demo, ck)


def test_cost_of_first_call_is_kept_when_the_second_call_fails(demo, store, embedder, monkeypatch):
    from pytest import approx

    import worktown.harness.harness as H

    demo.cag.mode = "tiered"
    ck = load_cached_knowledge(demo)
    branches = next(d for d in ck.library.values() if d.source == "branches-and-timings.md")
    real = H.retrieve
    monkeypatch.setattr(H, "retrieve", lambda *a, **k: [h for h in real(*a, **k)
                                                        if h.chunk.source != "branches-and-timings.md"])
    demo.handoff.min_retrieval_score = 0.0

    class FailsSecond(Script):
        def answer(self, **kw):
            if self.calls:
                raise TimeoutError("API timed out")
            return super().answer(**kw)

    r = run_turn(demo, "When does the DHA Phase 6 branch open?", store=store, embedder=embedder,
                 llm=FailsSecond(_wants(branches.id)))
    first = cost_usd("claude-sonnet-5-5", 500, 10)
    assert r.outcome == "error" and r.handoff
    assert r.cost_usd == approx(first) and store.spend_since("demo", 0) == approx(first)


def test_open_request_for_unknown_document_hands_off_without_second_call(demo, store, embedder):
    demo.cag.mode = "tiered"
    llm = Script(_wants("d999"))
    r = run_turn(demo, "Where is the Gulshan branch?", store=store, embedder=embedder, llm=llm)
    assert len(llm.calls) == 1 and r.handoff and not r.opened


def test_open_is_off_when_disabled(demo, store, embedder):
    demo.cag.mode = "tiered"
    demo.cag.open_documents = False
    ck = load_cached_knowledge(demo)
    assert "open_documents" not in system_prompt(demo, ck)
    llm = Script(_wants(next(iter(ck.library))))
    run_turn(demo, "Where is the Gulshan branch?", store=store, embedder=embedder, llm=llm)
    assert len(llm.calls) == 1


def test_offline_fake_llm_uses_the_catalog(demo, store, embedder, monkeypatch):
    """The offline stand-in follows the same protocol, so `WORKTOWN_LLM=fake` demos shelf 4."""
    demo.cag.mode = "tiered"
    import worktown.harness.harness as H
    real = H.retrieve
    monkeypatch.setattr(H, "retrieve", lambda *a, **k: [h for h in real(*a, **k)
                                                        if h.chunk.source != "branches-and-timings.md"])
    r = run_turn(demo, "Is there parking at the DHA Phase 6 branch?", store=store, embedder=embedder,
                 llm=FakeLLM())
    assert r.outcome == "answered", (r.outcome, r.reason)
    assert r.opened == ["branches-and-timings.md"] and "DHA" in r.reply  # read from the opened doc


def test_cache_writes_are_billed():
    from pytest import approx

    base = cost_usd("claude-sonnet-5-5", 1000, 100)
    assert cost_usd("claude-sonnet-5-5", 1000, 100, cache_write=10_000, ttl="1h") == approx(base + 0.04)
    assert cost_usd("claude-sonnet-5-5", 1000, 100, cache_write=10_000) == approx(base + 0.025)
    # Reads: $0.10 per 1M on Sonnet 5.5 (5% of input), 10% on models without their own rate.
    assert cost_usd("claude-sonnet-5-5", 0, 0, cache_read=1_000_000) == approx(0.10)
    assert cost_usd("claude-haiku-5-5", 0, 0, cache_read=1_000_000) == approx(0.01)

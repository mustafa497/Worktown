"""JSON API sources (knowledge base) and live sources (fetched at question time), offline."""
from worktown.config import LiveSource
from worktown.harness import live as live_mod
from worktown.harness.harness import run_turn
from worktown.ingest import pipeline
from worktown.ingest.jsondocs import json_to_markdown
from worktown.interfaces import LLMResult

MOVIES = [{
    "id": "F1", "filmCode": "F1", "title": "Space Cats", "genre": "Comedy", "duration": "95 min",
    "poster": "https://cdn.example/p.jpg", "cast": "",
    "screens": {"GOLD-2": {"type": "2D", "sessions": [
        {"sessionId": "9", "displayTime": "7:45 PM", "businessDate": "2026-12-05", "seatsAvailable": 31}]}},
    "description": "<p>A <b>cat</b> crew lands on Mars.</p>", "cinemaName": "CINEPAX OCEAN MALL",
}]


def test_json_to_markdown_is_readable_and_drops_media_and_ids():
    md = json_to_markdown(MOVIES)
    assert "## Space Cats" in md and "- Genre: Comedy" in md and "- Duration: 95 min" in md
    assert "Display time: 7:45 PM; Business date: 2026-12-05; Seats available: 31" in md
    assert "  - Gold-2:" in md  # nesting kept: the session sits under its screen
    assert "A cat crew lands on Mars." in md and "<p>" not in md
    assert "cdn.example" not in md and "F1" not in md and "Session id" not in md and "Cast" not in md


def test_object_wrapping_a_list_and_single_objects():
    assert "## A" in json_to_markdown({"count": 2, "results": [{"name": "A"}, {"name": "B"}]})
    md = json_to_markdown({"slug": "faq", "title": "FAQ", "content_html": "<h4>Refunds?</h4><p>No.</p>"})
    assert "## FAQ" in md and "Refunds?" in md and "slug" not in md.lower()


def _cfg_with_json_source(demo):
    from worktown.config import JsonSource
    demo.json_sources = [JsonSource(name="movies", url="https://api.example/movies", title="Now showing")]
    return demo


def test_build_saves_json_sources_and_keeps_last_copy_on_failure(demo, monkeypatch):
    cfg = _cfg_with_json_source(demo)
    monkeypatch.setattr("worktown.ingest.jsondocs.fetch_json", lambda url, **kw: MOVIES)
    events = list(pipeline.refresh_json_sources(cfg))
    path = cfg.docs_dir / "web" / "json-movies.md"
    assert events == [] and path.exists()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("<!-- source: https://api.example/movies -->") and "## Space Cats" in text

    def down(url, **kw):
        raise ConnectionError("api down")
    monkeypatch.setattr("worktown.ingest.jsondocs.fetch_json", down)
    events = list(pipeline.refresh_json_sources(cfg))
    assert events and events[0]["stage"] == "error"
    assert path.read_text(encoding="utf-8") == text  # last good copy kept


class _Recorder:
    def __init__(self, answer):
        self.answer_text, self.calls = answer, []

    def answer(self, **kw):
        self.calls.append(kw)
        return LLMResult(answer=self.answer_text, answerable=True, confidence=0.9, used_sources=[1],
                         model="claude-sonnet-5-5", input_tokens=900, output_tokens=40)


def test_live_source_feeds_the_model_bypasses_floor_and_grounds_numbers(demo, store, embedder, monkeypatch):
    demo.live_sources = [LiveSource(name="showtimes", url="https://api.example/movies",
                                    keywords=["showtime", "showing"])]
    demo.handoff.min_retrieval_score = 0.99  # knowledge base can't pass: only live data can
    demo.cag.enabled = False
    monkeypatch.setattr(live_mod, "fetch_live", lambda s: (json_to_markdown(MOVIES), "2026-12-05 18:00"))
    llm = _Recorder("Space Cats is showing at 7:45 PM today at Ocean Mall.")
    r = run_turn(demo, "What is showing tonight?", store=store, embedder=embedder, llm=llm)
    assert llm.calls and "Space Cats" in llm.calls[0]["context"]
    assert '<source n="live"' in llm.calls[0]["context"]
    assert r.outcome == "answered" and "7:45" in r.reply  # live numbers pass the grounding check
    assert r.route.endswith("+live")


def test_question_without_keyword_never_fetches(demo, store, embedder, monkeypatch):
    demo.live_sources = [LiveSource(name="showtimes", url="https://api.example/movies", keywords=["showtime"])]

    def must_not_fetch(s):
        raise AssertionError("no keyword, no live request")
    monkeypatch.setattr(live_mod, "fetch_live", must_not_fetch)
    run_turn(demo, "How much is a hot desk per month?", store=store, embedder=embedder,
             llm=_Recorder("A hot desk is Rs 18,000 per month."))


def test_empty_live_list_is_an_answer_not_a_missing_source(demo):
    # karpov-chess-club: no tournaments scheduled -> "[]". The bot must be able to say so.
    from worktown.config import LiveSource
    from worktown.harness.live import live_block

    demo.live_sources = [LiveSource(name="t", url="https://x.co/api/t", title="Upcoming tournaments",
                                    keywords=["tournament"])]
    block = live_block(demo, "any upcoming tournament?", fetch=lambda s: ("", "2026-12-05 10:00"))
    assert "Upcoming tournaments" in block and "nothing is listed right now" in block
    assert live_block(demo, "any upcoming tournament?", fetch=lambda s: ("", "")) == ""  # never fetched

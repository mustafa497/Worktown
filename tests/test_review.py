"""Change 3: review chunks before customers see them."""
import pytest
from fastapi.testclient import TestClient

from worktown.interfaces import Chunk
from worktown.review import flags, load_overrides


def _c(text, h, heading="H", doc_type="text"):
    return Chunk("t", "s", "T", heading, text, 0, h, doc_type=doc_type)


def test_each_flag_rule():
    company = "Acme"
    chunks = [
        _c("Acme - T > H\nA full paragraph about our weekend chess programme for juniors and adults, every Saturday.", "ok"),
        _c("Acme - T > H\nA full paragraph about our weekend chess programme for juniors and adults, every Saturday.", "dup"),
        _c("Acme - T > H\nCall us.", "short"),
        _c("Acme - T > Our coaches\nOur coaches", "head", heading="Our coaches"),
        _c("T > H\nA long enough paragraph that never names the business anywhere in its first line.", "noco"),
        _c("Acme - T > H\nLorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.", "lorem"),
        _c("Acme - T > Fees\nWeekend | 3 months | PKR 5,000\nWeekday | 6 months | PKR 9,000 and more text", "pipe"),
        _c("Acme - T > Fees\nPlan: Weekend; Fee: 5,000", "row", doc_type="table"),
    ]
    f = flags(chunks, company)
    assert "ok" not in f and "row" not in f and "row2" not in f  # a short table row is a fine chunk
    assert f["dup"] == ["duplicate"]
    assert f["short"] == ["short"]
    assert "heading_only" in f["head"]
    assert f["noco"] == ["no_company"]
    assert "placeholder" in f["lorem"]
    assert "row_missing_headers" in f["pipe"]


@pytest.fixture
def api(demo, store, embedder, monkeypatch):
    import worktown.api.app as appmod
    import worktown.embed as emb
    import worktown.store as st

    monkeypatch.setattr(st, "_store", store)
    emb.get_embedder.cache_clear()
    return TestClient(appmod.app)


def _first_chunk(api, source="faq.md"):
    data = api.get("/api/clients/demo/chunks", params={"source": source}).json()
    return data["sources"][0]["chunks"][0]


def test_list_shows_chunks_with_type_windows_and_flags(api):
    data = api.get("/api/clients/demo/chunks").json()
    assert data["total"] > 0 and data["flag_text"]
    c = data["sources"][0]["chunks"][0]
    assert {"hash", "heading_path", "doc_type", "chars", "windows", "text", "flags"} <= set(c)
    faq = next(s for s in data["sources"] if s["source"] == "faq.md")
    assert faq["doc_type"] == "faq"


def test_exclude_removes_from_retrieval_and_survives_rebuild(api, demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest
    from worktown.retrieval import retrieve

    c = _first_chunk(api)
    r = api.put(f"/api/clients/demo/chunks/{c['hash']}", json={"action": "exclude", "note": "wrong"})
    assert r.status_code == 200
    def found():
        return any(h.chunk.content_hash == c["hash"]
                   for h in retrieve(demo, c["text"], store=store, embedder=embedder, reranker=None, top_k=50))
    assert not found()
    events = list(run_ingest(demo, store=store, embedder=embedder))
    assert any(e["stage"] == "overrides" for e in events)
    assert not found() and store.chunk_by_hash("demo", c["hash"]) is None


def test_edit_reembeds_one_chunk_and_survives_rebuild(api, demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest

    c = _first_chunk(api)
    before = {x.content_hash: x.text for x in store.chunks("demo")}
    api.put(f"/api/clients/demo/chunks/{c['hash']}", json={"action": "edit", "text": "Tours are free, 20 minutes."})
    after = {x.content_hash: x.text for x in store.chunks("demo")}
    changed = [h for h in before if before[h] != after.get(h)]
    assert changed == [c["hash"]]
    assert after[c["hash"]] == c["heading_path"] + "\nTours are free, 20 minutes."  # first line kept
    list(run_ingest(demo, store=store, embedder=embedder))
    assert store.chunk_by_hash("demo", c["hash"]).text.endswith("Tours are free, 20 minutes.")


def test_stale_override_is_reported_not_applied(api, demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest

    c = _first_chunk(api)
    api.put(f"/api/clients/demo/chunks/{c['hash']}", json={"action": "edit", "text": "Old correction."})
    doc = demo.docs_dir / "faq.md"
    doc.write_text(doc.read_text(encoding="utf-8").replace("Tours are free", "Tours cost nothing"), encoding="utf-8")
    done = list(run_ingest(demo, store=store, embedder=embedder))[-1]
    assert any("no longer match" in w for w in done["warnings"])
    status = api.get("/api/clients/demo/chunks").json()["overrides"]
    assert len(status) == 1 and status[0]["stale"] is True
    assert not any(x.text.endswith("Old correction.") for x in store.chunks("demo"))


def test_remove_override_restores_on_next_build(api, demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest

    c = _first_chunk(api)
    api.put(f"/api/clients/demo/chunks/{c['hash']}", json={"action": "exclude"})
    assert api.delete(f"/api/clients/demo/chunks/{c['hash']}/override").json()["rebuild_needed"]
    assert load_overrides(demo) == {}
    list(run_ingest(demo, store=store, embedder=embedder))
    assert store.chunk_by_hash("demo", c["hash"]) is not None


def test_bad_override_requests(api):
    assert api.put("/api/clients/demo/chunks/nope", json={"action": "exclude"}).status_code == 404
    c = _first_chunk(api)
    assert api.put(f"/api/clients/demo/chunks/{c['hash']}", json={"action": "edit"}).status_code == 422
    assert api.put(f"/api/clients/demo/chunks/{c['hash']}", json={"action": "delete"}).status_code == 422


class _FakeReranker:
    def scores(self, query, texts):
        hit = "tour" in query.lower()
        return [0.9 if hit and "tour" in t.lower() else 0.0001 for t in texts]


def test_debug_search_shows_candidates_scores_and_decision(demo, store, embedder):
    from worktown.review import debug_search

    out = debug_search(demo, "Can I take a tour before joining?", store=store, embedder=embedder,
                       reranker=_FakeReranker())
    assert out["decision"] == "answer" and out["language"] == "english"
    rows = out["candidates"]
    assert 1 <= len(rows) <= 12 and rows[0]["rerank"] == 0.9 and "tour" in rows[0]["preview"].lower()
    assert sum(r["in_top_k"] for r in rows) == min(len(rows), demo.retrieval.top_k)
    # unrelated chunks (reranker < 0.001) are shown but not sent to the model, as in the harness
    assert all(not r["sent_to_model"] for r in rows if r["rerank"] < 0.001)
    off = debug_search(demo, "What is the capital of France?", store=store, embedder=embedder,
                       reranker=_FakeReranker())
    assert off["decision"] == "hand off"
    # settled before any search, as in run_turn
    assert debug_search(demo, "hello", store=store, embedder=embedder, reranker=_FakeReranker())["decision"] == "greeting"


@pytest.mark.parametrize("mode", ["full", "tiered"])
def test_overrides_reach_the_cached_prompt_and_opened_documents(api, demo, mode):
    """Search is not the only way to the model: whole documents ride in the cached prompt (full
    mode, pins) or are opened from the catalog (tiered)."""
    from worktown.cag import load_cached_knowledge

    demo.cag.mode, demo.cag.pinned = mode, ["membership*"]

    def seen() -> str:
        ck = load_cached_knowledge(demo)
        return ck.text + ck.catalog + "".join(d.text for d in ck.library.values())

    chunks = api.get("/api/clients/demo/chunks", params={"source": "faq.md"}).json()["sources"][0]["chunks"]
    gone, fixed, kept = chunks[0], chunks[1], chunks[2]
    body = {c["hash"]: c["text"].split("\n", 1)[1] for c in chunks}
    assert body[gone["hash"]] in seen()
    api.put(f"/api/clients/demo/chunks/{gone['hash']}", json={"action": "exclude"})
    api.put(f"/api/clients/demo/chunks/{fixed['hash']}", json={"action": "edit", "text": "Corrected by a person."})
    text = seen()
    assert body[gone["hash"]] not in text and gone["heading"] not in text
    assert body[fixed["hash"]] not in text and "Corrected by a person." in text
    assert body[kept["hash"]] in text and seen() == text  # byte-stable for the prompt cache
    api.delete(f"/api/clients/demo/chunks/{gone['hash']}/override")
    assert body[gone["hash"]] in seen()


def test_hand_written_override_applies_on_next_build(api, demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest
    from worktown.review import save_overrides

    c = _first_chunk(api)
    save_overrides(demo, {c["hash"]: {"action": "exclude"}})  # no source given
    list(run_ingest(demo, store=store, embedder=embedder))
    assert store.chunk_by_hash("demo", c["hash"]) is None


def test_exclude_names_the_next_chunk_when_it_repeats_the_end(api, demo, store, embedder):
    from worktown.ingest.pipeline import run_ingest

    text = "# Notes\n" + "\n\n".join(f"Paragraph {i} says something about lockers. " + "It goes on for a while here. " * 12
                                   for i in range(6))
    (demo.docs_dir / "notes.md").write_text(text, encoding="utf-8")
    list(run_ingest(demo, store=store, embedder=embedder))
    first, second = store.chunks("demo", "notes.md")[:2]
    r = api.put(f"/api/clients/demo/chunks/{first.content_hash}", json={"action": "exclude"}).json()
    assert r["applied"] and r["repeated_in"] == second.content_hash


def test_review_is_tenant_scoped(api, workspace, demo):
    import shutil

    shutil.copytree(workspace / "clients" / "demo", workspace / "clients" / "other")
    c = _first_chunk(api)
    assert api.get("/api/clients/other/chunks").json()["total"] == 0
    assert api.put(f"/api/clients/other/chunks/{c['hash']}", json={"action": "exclude"}).status_code == 404

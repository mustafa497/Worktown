"""Onboarding: industry questions become a pinned knowledge document and sensible defaults."""
import pytest
from fastapi.testclient import TestClient

from worktown import onboarding as O


def test_intake_markdown_keeps_only_answered_questions():
    md = O.intake_markdown("Karachi Bites", O.Intake(industry="restaurant", answers={
        "prices": "Zinger burger Rs 650", "hours": "  ", "delivery": "DHA, Rs 150"}))
    assert md.startswith("# Karachi Bites: owner's answers")
    assert "## Menu and prices\nZinger burger Rs 650" in md
    assert "Delivery areas" in md and "Opening hours" not in md  # blank answer left out
    assert O.intake_markdown("X", O.Intake(answers={"prices": ""})) == ""


def test_daily_budget_scales_with_volume_and_has_a_floor():
    assert O.daily_budget_usd("Under 1,000") == 2.0
    assert O.daily_budget_usd("20,000–100,000") == 47.0  # 100k * 0.0047 / 30 * 3
    assert O.monthly_cost_usd("1,000–5,000") == 23.5


def test_options_lists_every_industry_with_its_questions():
    opts = O.options()
    ids = [i["id"] for i in opts["industries"]]
    assert ids[-1] == "other" and "healthcare" in ids
    assert all(i["questions"] for i in opts["industries"])
    assert opts["company_sizes"][1] == "2–9" and "Pakistan" in opts["countries"]


def test_apply_intake_sets_industry_defaults_and_writes_the_doc(workspace):
    from worktown import config as C
    cfg = C.new_client("city-clinic", "City Clinic")
    O.apply_intake(cfg, O.Intake(industry="healthcare", company_size="10–49", country="Pakistan",
                                 monthly_messages="1,000–5,000",
                                 answers={"prices": "GP consultation Rs 2,000", "refunds": "No refunds after a visit."}))
    assert cfg.profile.industry == "healthcare" and "appointment" in cfg.profile.intents
    assert "medical advice" in cfg.topics.never_answer and "diagnosis" in cfg.topics.never_answer
    assert "refunds" not in cfg.topics.never_answer  # the owner wrote the policy down
    assert cfg.topics.never_answer.count("medical advice") == 1
    assert "emergency" in cfg.handoff.keywords
    assert cfg.languages == ["english", "urdu", "roman_urdu"]
    assert cfg.identity.tone == "calm, clear, professional"
    assert cfg.budget.daily_usd == 3.0
    assert cfg.cag.pinned[0] == "intake*"
    assert "Rs 2,000" in (cfg.docs_dir / "intake.md").read_text(encoding="utf-8")


def test_intake_price_is_in_the_cached_prompt(workspace):
    """The point of the questions: a price typed at onboarding is in the cached prompt (full and
    tiered mode), which is the text the number check grounds replies against."""
    from worktown import config as C
    from worktown.cag import load_cached_knowledge
    cfg = C.new_client("karachi-bites", "Karachi Bites")
    O.apply_intake(cfg, O.Intake(industry="restaurant", answers={"prices": "Zinger burger Rs 650"}))
    for mode in ("full", "tiered"):
        cfg.cag.mode = mode
        ck = load_cached_knowledge(cfg)
        assert any(s.endswith("intake.md") for s in ck.sources), mode
        assert "Rs 650" in ck.text


@pytest.fixture
def api(demo, store, monkeypatch):
    import worktown.api.app as appmod
    import worktown.store as st
    monkeypatch.setattr(st, "_store", store)
    return TestClient(appmod.app)


def test_api_creates_a_client_from_onboarding(api):
    assert api.get("/api/onboarding").json()["industries"]
    r = api.post("/api/clients", json={
        "client_id": "hunza-tours", "company_name": "Hunza Tours", "industry": "travel",
        "country": "United Kingdom", "monthly_messages": "Under 1,000",
        "answers": {"prices": "Hunza 5 days Rs 85,000 per person"}})
    assert r.status_code == 200
    cfg = api.get("/api/clients/hunza-tours").json()["config"]
    assert cfg["profile"]["industry"] == "travel"
    assert "visa guarantees" in cfg["topics"]["never_answer"]
    assert cfg["languages"] == ["english"]
    assert "intake.md" in str(api.get("/api/clients/hunza-tours/files").json())
    # The short form still works and leaves the defaults alone.
    assert api.post("/api/clients", json={"client_id": "plain-co", "company_name": "Plain"}).status_code == 200
    assert api.get("/api/clients/plain-co").json()["config"]["profile"]["industry"] == ""

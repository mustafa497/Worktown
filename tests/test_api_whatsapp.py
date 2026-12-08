import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api(demo, store, embedder, monkeypatch):
    import worktown.api.app as appmod
    import worktown.embed as emb
    import worktown.store as st

    monkeypatch.setattr(st, "_store", store)
    emb.get_embedder.cache_clear()
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "secret-token")
    monkeypatch.setenv("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://bot.example.com")
    return TestClient(appmod.app)


def _sign(url, params, token="secret-token"):
    from twilio.request_validator import RequestValidator

    return RequestValidator(token).compute_signature(url, params)


def test_client_lifecycle(api):
    assert api.post("/api/clients", json={"client_id": "acme", "company_name": "Acme"}).status_code == 200
    assert api.post("/api/clients", json={"client_id": "acme", "company_name": "Acme"}).status_code == 409
    r = api.post("/api/clients/acme/files", files=[
        ("files", ("prices.md", b"# Prices\nWidgets cost Rs 500 each.", "text/markdown")),
        ("files", ("virus.exe", b"MZ", "application/octet-stream")),
    ])
    assert [s["path"] for s in r.json()["saved"]] == ["prices.md"]
    assert r.json()["rejected"][0]["reason"] == "unsupported type"
    body = api.get("/api/clients/acme/build").text
    assert '"stage": "done"' in body
    up = api.put("/api/clients/acme/config", json={"topics": {"never_answer": ["discounts"]}})
    assert up.json()["config"]["topics"]["never_answer"] == ["discounts"]
    assert api.put("/api/clients/acme/config", json={"client_id": "x"}).status_code == 422


def test_path_traversal_rejected(api):
    assert api.delete("/api/clients/demo/files/..%2F..%2Fclient.yaml").status_code in (400, 404)


def test_chat_endpoint(api):
    r = api.post("/api/clients/demo/chat", json={"message": "Can I talk to a human?"})
    assert r.status_code == 200 and r.json()["outcome"] == "handoff_requested"


def test_whatsapp_rejects_bad_signature(api):
    r = api.post("/channels/whatsapp/demo", data={"From": "whatsapp:+923001234567", "Body": "hi",
                                                  "MessageSid": "SM1"},
                 headers={"X-Twilio-Signature": "nope"})
    assert r.status_code == 403


def test_whatsapp_valid_message_is_answered_once(api, monkeypatch):
    import worktown.channels.twilio_whatsapp as wa

    sent = []
    monkeypatch.setattr(wa.TwilioWhatsAppChannel, "__init__", lambda self, cfg: None)
    monkeypatch.setattr(wa.TwilioWhatsAppChannel, "send", lambda self, to, text: sent.append((to, text)))
    params = {"From": "whatsapp:+923001234567", "To": "whatsapp:+14155238886", "Body": "Salam",
              "MessageSid": "SM123", "NumMedia": "0"}
    sig = _sign("https://bot.example.com/channels/whatsapp/demo", params)
    for _ in range(2):  # Twilio retry: second delivery must be ignored
        r = api.post("/channels/whatsapp/demo", data=params, headers={"X-Twilio-Signature": sig})
        assert r.status_code == 200 and "<Response>" in r.text
    assert len(sent) == 1
    assert sent[0][0] == "whatsapp:+923001234567" and "Hana" in sent[0][1]


def test_split_long_messages():
    from worktown.channels.twilio_whatsapp import split_message

    parts = split_message("\n\n".join(["x" * 900] * 4))
    assert all(len(p) <= 1500 for p in parts) and len(parts) >= 3


def test_evals_retrieval_gate(demo, store, embedder):
    from worktown.evals import run_evals

    rep = run_evals(demo, store=store, embedder=embedder, with_generation=False)
    assert rep.n == 24 and rep.hit_at_k >= 0.8, rep.failures

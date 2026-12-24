import pytest
from fastapi.testclient import TestClient

KEY = {"X-Bridge-Key": "bridge-secret"}


@pytest.fixture
def api(demo, store, embedder, monkeypatch):
    import worktown.api.app as appmod
    import worktown.embed as emb
    import worktown.store as st
    from worktown import config as C
    from worktown.channels import baileys_bridge as bb

    monkeypatch.setattr(st, "_store", store)
    monkeypatch.setattr(bb, "_paused", {})
    emb.get_embedder.cache_clear()
    monkeypatch.setenv("BRIDGE_API_KEY", "bridge-secret")
    demo.channels.baileys.enabled = True
    demo.channels.baileys.allow_from = ["0300 1234567"]
    C.save_client(demo)
    return TestClient(appmod.app)


def _msg(mid="M1", text="Can I talk to a human?", **kw):
    return {"agent_id": "demo", "jid": "923001234567@s.whatsapp.net", "wa_message_id": mid,
            "wa_message_ids": [mid], "msg_type": "text", "text": text, **kw}


def test_requires_the_bridge_key(api, monkeypatch):
    assert api.post("/internal/wa/inbound", json=_msg()).status_code == 401
    assert api.post("/internal/wa/inbound", json=_msg(), headers={"X-Bridge-Key": "no"}).status_code == 401
    monkeypatch.delenv("BRIDGE_API_KEY")
    assert api.post("/internal/wa/inbound", json=_msg(), headers=KEY).status_code == 503


def test_disabled_client_is_refused(api, demo):
    from worktown import config as C

    demo.channels.baileys.enabled = False
    C.save_client(demo)
    assert api.post("/internal/wa/inbound", json=_msg(), headers=KEY).status_code == 404


def test_message_is_answered_once_in_bridge_format(api):
    r = api.post("/internal/wa/inbound", json=_msg(), headers=KEY).json()
    assert r["status"] == "reply"
    assert r["bubbles"] and r["bubbles"][0]["type"] == "text" and r["bubbles"][0]["content"]
    assert r["meta"]["action"] == "handoff"  # "talk to a human" -> handoff_requested
    assert r["wa_message_ids_acked"] == ["M1"]
    again = api.post("/internal/wa/inbound", json=_msg(), headers=KEY).json()
    assert again["status"] == "duplicate"


def test_only_allowed_numbers_get_replies(api):
    stranger = _msg("M2", jid="923339999999@s.whatsapp.net")
    assert api.post("/internal/wa/inbound", json=stranger, headers=KEY).json()["status"] == "ignored_not_allowed"
    # Newer WhatsApp hides the number behind a LID; the bridge passes it as sender_pn.
    lid = _msg("M3", jid="12345@lid", sender_pn="923001234567@s.whatsapp.net")
    assert api.post("/internal/wa/inbound", json=lid, headers=KEY).json()["status"] == "reply"
    unknown_lid = _msg("M4", jid="12345@lid")
    assert api.post("/internal/wa/inbound", json=unknown_lid, headers=KEY).json()["status"] == "ignored_not_allowed"


def test_owner_typing_pauses_that_chat(api):
    jid = "923001234567@s.whatsapp.net"
    assert api.post("/internal/wa/from-me", json={"agent_id": "demo", "jid": jid, "text": "main dekhta hoon"},
                    headers=KEY).json() == {"status": "ok"}
    r = api.post("/internal/wa/inbound", json=_msg("M5"), headers=KEY).json()
    assert r["status"] == "ignored_owner_in_control"


def test_voice_note_gets_text_only_reply(api):
    from worktown.channels.baileys_bridge import MEDIA_REPLY

    r = api.post("/internal/wa/inbound", json=_msg("M6", text="", msg_type="audio"), headers=KEY).json()
    assert r["bubbles"] == [{"type": "text", "content": MEDIA_REPLY}]


def test_bookkeeping_routes_acknowledge(api):
    for route in ("receipt", "delivered", "bot-sent", "session-event"):
        r = api.post(f"/internal/wa/{route}", json={"agent_id": "demo"}, headers=KEY)
        assert r.status_code == 200 and r.json() == {"status": "ok"}
    assert api.post("/internal/wa/pending-recovery", json={"agent_id": "demo"}, headers=KEY).json() == {"batches": []}
    assert api.post("/internal/wa/receipt", json={"agent_id": "demo"}).status_code == 401


def test_phone_parsing():
    from worktown.channels.baileys_bridge import allowed_sender, phone_digits

    assert phone_digits("923001234567@s.whatsapp.net") == "923001234567"
    assert phone_digits("923001234567:12@s.whatsapp.net") == "923001234567"  # device suffix
    assert phone_digits("12345@lid") == ""
    assert allowed_sender([], "anything")
    assert allowed_sender(["+92 300-1234567"], "923001234567@s.whatsapp.net")
    assert allowed_sender(["03001234567"], None, "923001234567@s.whatsapp.net")
    assert not allowed_sender(["03001234567"], "923339999999@s.whatsapp.net")

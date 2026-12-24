"""WhatsApp via a Baileys bridge (bridge/, Node.js): an unofficial WhatsApp Web session.

The bridge holds the WhatsApp connection and owns all pacing (read ticks, typing). It POSTs
events to /internal/wa/* and sends whatever `bubbles` the inbound route returns. Worktown only
answers: the same run_turn as Twilio, so guardrails and the grounding check apply unchanged.

The bridge's session id (agent_id) is the client_id. Every request must carry the shared
secret in X-Bridge-Key (env BRIDGE_API_KEY); without it set, the routes refuse to work.

Testing on a personal number:
- `allow_from`: only these numbers get bot replies; empty = everyone.
- When the owner types in a chat from the linked phone, the bot stays quiet in that chat for
  `owner_pause_minutes` (in memory: a restart clears it).
"""
from __future__ import annotations

import hmac
import logging
import os
import time
import uuid

from fastapi import APIRouter, Header, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from .. import config as C
from ..harness.harness import run_turn
from ..store import get_store
from .twilio_whatsapp import split_message, whatsapp_address

log = logging.getLogger("worktown.baileys")
router = APIRouter(prefix="/internal/wa")

MEDIA_REPLY = "Thanks! I can only read text messages for now. Please type your question."
_paused: dict[tuple[str, str], float] = {}  # (client_id, chat jid) -> pause ends (epoch seconds)


def _check_key(got: str | None) -> None:
    want = os.environ.get("BRIDGE_API_KEY", "").strip()
    if not want:
        raise HTTPException(503, "BRIDGE_API_KEY is not set")
    if not hmac.compare_digest((got or "").encode(), want.encode()):
        raise HTTPException(401, "bad bridge key")


def _client(agent_id: str) -> C.ClientConfig:
    try:
        cfg = C.load_client(agent_id)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, "unknown agent") from e
    if not cfg.channels.baileys.enabled:
        raise HTTPException(404, "baileys not enabled for this client")
    return cfg


def phone_digits(value: str | None) -> str:
    """Digits of a phone number or a phone JID ("923001234567@s.whatsapp.net"). LID JIDs
    ("1234@lid") are not phone numbers: ''."""
    v = (value or "").strip()
    if v.endswith("@lid"):
        return ""
    v = v.split("@", 1)[0].split(":", 1)[0]
    return "".join(ch for ch in v if ch.isdigit())


def allowed_sender(allow_from: list[str], *ids: str | None) -> bool:
    if not allow_from:
        return True
    allowed = {whatsapp_address(n).removeprefix("whatsapp:+") for n in allow_from if n.strip()}
    return any(phone_digits(i) in allowed for i in ids if phone_digits(i))


def owner_pause(client_id: str, jid: str, minutes: int) -> None:
    _paused[(client_id, jid)] = time.time() + minutes * 60


def paused(client_id: str, jid: str) -> bool:
    until = _paused.get((client_id, jid))
    if until and until > time.time():
        return True
    _paused.pop((client_id, jid), None)
    return False


class Inbound(BaseModel):
    agent_id: str
    jid: str
    remote_jid_alt: str | None = None
    sender_pn: str | None = None
    push_name: str | None = None
    wa_message_id: str
    wa_message_ids: list[str] = []
    msg_type: str = "text"
    text: str | None = ""
    audio_base64: str | None = None
    mimetype: str | None = None
    trace_id: str | None = None


class FromMe(BaseModel):
    agent_id: str
    jid: str
    text: str | None = ""
    wa_message_id: str | None = None


def _reply(payload: Inbound, text: str, meta: dict | None = None) -> dict:
    return {"status": "reply", "conversation_id": payload.jid, "wa_id": payload.jid,
            "turn_id": f"turn_{uuid.uuid4().hex[:12]}", "trace_id": payload.trace_id,
            "reaction": None, "wa_message_ids_acked": payload.wa_message_ids or [payload.wa_message_id],
            "bubbles": [{"type": "text", "content": part} for part in split_message(text)],
            "meta": meta or {}}


@router.post("/inbound")
async def inbound(payload: Inbound, x_bridge_key: str | None = Header(None)) -> dict:
    _check_key(x_bridge_key)
    cfg = _client(payload.agent_id)
    b = cfg.channels.baileys
    store = get_store()
    ids = payload.wa_message_ids or [payload.wa_message_id]
    # Seen-check every id (no short-circuit), so a retried batch is answered once.
    if not [i for i in ids if store.first_time_seen(f"baileys:{cfg.client_id}:{i}")]:
        return {"status": "duplicate"}
    if not allowed_sender(b.allow_from, payload.sender_pn, payload.remote_jid_alt, payload.jid):
        log.info("baileys %s: ignored %s (not in allow_from)", cfg.client_id,
                 payload.sender_pn or payload.remote_jid_alt or payload.jid)
        return {"status": "ignored_not_allowed"}
    if paused(cfg.client_id, payload.jid):
        return {"status": "ignored_owner_in_control"}
    text = (payload.text or "").strip()
    if not text:
        return _reply(payload, MEDIA_REPLY) if payload.msg_type == "audio" else {"status": "ignored_empty"}
    sender = phone_digits(payload.sender_pn) or phone_digits(payload.remote_jid_alt) or payload.jid
    res = await run_in_threadpool(run_turn, cfg, text, user_ref=f"wa:{sender}", channel="whatsapp",
                                  store=store)
    return _reply(payload, res.reply, {"model_served": res.model, "latency_ms": res.latency_ms,
                                       "llm_cost_usd": res.cost_usd, "detected_language": res.language,
                                       "action": "handoff" if res.handoff else "none"})


@router.post("/from-me")
async def from_me(payload: FromMe, x_bridge_key: str | None = Header(None)) -> dict:
    """The owner typed from the linked phone: they are handling this chat."""
    _check_key(x_bridge_key)
    cfg = _client(payload.agent_id)
    minutes = cfg.channels.baileys.owner_pause_minutes
    if minutes > 0:
        owner_pause(cfg.client_id, payload.jid, minutes)
    return {"status": "ok"}


@router.post("/session-event")
async def session_event(payload: dict, x_bridge_key: str | None = Header(None)) -> dict:
    _check_key(x_bridge_key)
    log.info("baileys session %s: %s (%s) %s", payload.get("agent_id"), payload.get("event"),
             payload.get("wa_status"), payload.get("detail") or "")
    return {"status": "ok"}


@router.post("/pending-recovery")
async def pending_recovery(payload: dict, x_bridge_key: str | None = Header(None)) -> dict:
    """Replies owed from before a bridge restart. Worktown answers inline, so none are queued."""
    _check_key(x_bridge_key)
    return {"batches": []}


@router.post("/receipt")
@router.post("/delivered")
@router.post("/bot-sent")
async def acknowledge(payload: dict, x_bridge_key: str | None = Header(None)) -> dict:
    """Bookkeeping the bridge reports (message received, bubble delivered, echo id). Traces
    already record each turn, so these are only acknowledged."""
    _check_key(x_bridge_key)
    return {"status": "ok"}

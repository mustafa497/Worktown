"""WhatsApp via Twilio.

Inbound: Twilio POSTs form data to /channels/whatsapp/{client_id}. We verify
X-Twilio-Signature, dedupe on MessageSid, return empty TwiML at once (Twilio
times out at 15s), then answer in the background and reply through the REST API.
"""
from __future__ import annotations

import logging
import os

from ..config import ClientConfig, TwilioWhatsApp

log = logging.getLogger("worktown.whatsapp")
MAX_BODY = 1500  # Twilio WhatsApp limit is 1600 chars per message
EMPTY_TWIML = '<?xml version="1.0" encoding="UTF-8"?><Response></Response>'


class MissingCredentials(RuntimeError):
    pass


def _env(name: str) -> str:
    v = os.environ.get(name, "").strip()
    if not v:
        raise MissingCredentials(f"environment variable {name} is not set")
    return v


def whatsapp_address(number: str) -> str:
    """Normalise a phone number to Twilio's "whatsapp:+<country><number>" form.

    Accepts "whatsapp:+92300...", "+92 300-1234567", "0092300..." and local "0300..." numbers.
    Local numbers (leading 0) get WORKTOWN_DEFAULT_COUNTRY_CODE, default +92 (Pakistan).
    """
    n = number.strip().removeprefix("whatsapp:")
    n = "".join(ch for ch in n if ch.isdigit() or ch == "+")
    if n.startswith("00"):
        n = "+" + n[2:]
    elif n.startswith("0"):
        cc = os.environ.get("WORKTOWN_DEFAULT_COUNTRY_CODE", "+92").strip()
        n = "+" + cc.lstrip("+") + n[1:]  # accept "971" as well as "+971"
    elif not n.startswith("+"):
        n = "+" + n
    return "whatsapp:" + n


def credentials(wa: TwilioWhatsApp) -> tuple[str, str, str]:
    sid, token, frm = _env(wa.account_sid_env), _env(wa.auth_token_env), _env(wa.from_number_env)
    return sid, token, whatsapp_address(frm)


def verify_signature(wa: TwilioWhatsApp, url: str, params: dict, signature: str) -> bool:
    if not wa.validate_signature:
        return True
    from twilio.request_validator import RequestValidator

    token = _env(wa.auth_token_env)
    return RequestValidator(token).validate(url, params, signature or "")


def split_message(text: str, limit: int = MAX_BODY) -> list[str]:
    parts, cur = [], ""
    for para in text.split("\n\n"):
        while len(para) > limit:
            parts.append(para[:limit])
            para = para[limit:]
        if len(cur) + len(para) + 2 > limit and cur:
            parts.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


class TwilioWhatsAppChannel:
    name = "whatsapp"

    def __init__(self, cfg: ClientConfig):
        self.cfg = cfg
        sid, token, self.from_ = credentials(cfg.channels.whatsapp)
        from twilio.rest import Client

        self.client = Client(sid, token)

    def send(self, to: str, text: str) -> None:
        to = whatsapp_address(to)
        for part in split_message(text):
            self.client.messages.create(from_=self.from_, to=to, body=part)


def handle_inbound(cfg: ClientConfig, form: dict, run_turn, store) -> None:
    """Background task: answer one inbound WhatsApp message."""
    sender = form.get("From", "")
    body = (form.get("Body") or "").strip()
    try:
        channel = TwilioWhatsAppChannel(cfg)
    except MissingCredentials as e:
        log.error("whatsapp for %s not configured: %s", cfg.client_id, e)
        return
    try:
        if not body:
            if int(form.get("NumMedia", "0") or 0) > 0:
                channel.send(sender, "Thanks! I can only read text messages for now. Please type your question.")
            return
        res = run_turn(cfg, body, user_ref=sender, channel="whatsapp", store=store)
        channel.send(sender, res.reply)
        if res.handoff and cfg.handoff.human_whatsapp:
            who = form.get("ProfileName") or sender
            channel.send(cfg.handoff.human_whatsapp,
                         f"[{cfg.identity.company_name} bot] Handoff ({res.outcome}) from {who} "
                         f"{sender.removeprefix('whatsapp:')}:\n\"{body[:500]}\"")
    except Exception:
        log.exception("failed to answer whatsapp message for %s", cfg.client_id)

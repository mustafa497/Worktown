"""Client configuration: everything client-specific lives in clients/<id>/client.yaml.

No client names or client logic belong anywhere else in src/.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(os.environ.get("WORKTOWN_ROOT", Path(__file__).resolve().parents[2]))
CLIENTS_DIR = ROOT / "clients"
DATA_DIR = ROOT / "data"

CLIENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")


class Identity(BaseModel):
    company_name: str
    bot_name: str = "Assistant"
    tone: str = "warm, concise, professional"
    description: str = ""

    @property
    def named(self) -> bool:
        """False while the bot keeps a placeholder name: the greeting then does not introduce the bot
        at all, rather than saying "I'm Assistant"."""
        return self.bot_name.strip().lower() not in {"", "assistant", "bot", "support", "virtual assistant"}


_CONTACT = {
    "english": "You can also reach us at {human_contact}.",
    "roman_urdu": "Aap {human_contact} par bhi rabta kar sakte hain.",
    "urdu": "آپ {human_contact} پر بھی رابطہ کر سکتے ہیں۔",
}
HANDOFF_DEFAULTS: dict[str, dict[str, str]] = {
    "uncertain": {
        "english": "I'm not certain about that, so I've passed your question to our team. Someone will "
                   "get back to you during business hours ({business_hours}). " + _CONTACT["english"],
        "roman_urdu": "Is baare mein mujhe pakka maloom nahi, is liye maine aap ka sawal hamari team ko bhej "
                      "diya hai. Business hours ({business_hours}) mein koi aap se rabta karega. "
                      + _CONTACT["roman_urdu"],
        "urdu": "مجھے اس بارے میں یقین نہیں، اس لیے میں نے آپ کا سوال ہماری ٹیم کو بھیج دیا ہے۔ "
                "کاروباری اوقات ({business_hours}) میں کوئی آپ سے رابطہ کرے گا۔ " + _CONTACT["urdu"],
    },
    "requested": {
        "english": "Sure. I've passed your chat to our team, and someone will reply during business hours "
                   "({business_hours}). " + _CONTACT["english"],
        "roman_urdu": "Zaroor. Maine aap ki chat hamari team ko bhej di hai, business hours ({business_hours}) "
                      "mein koi jawab dega. " + _CONTACT["roman_urdu"],
        "urdu": "ضرور۔ میں نے آپ کی چیٹ ہماری ٹیم کو بھیج دی ہے، کاروباری اوقات ({business_hours}) میں "
                "کوئی جواب دے گا۔ " + _CONTACT["urdu"],
    },
    "topic": {
        "english": "That's something our team handles directly, so I've passed your message on. Someone will "
                   "reply during business hours ({business_hours}). " + _CONTACT["english"],
        "roman_urdu": "Yeh maamla hamari team khud dekhti hai, is liye maine aap ka message aage bhej diya hai. "
                      "Business hours ({business_hours}) mein koi jawab dega. " + _CONTACT["roman_urdu"],
        "urdu": "یہ معاملہ ہماری ٹیم خود دیکھتی ہے، اس لیے میں نے آپ کا پیغام آگے بھیج دیا ہے۔ کاروباری اوقات "
                "({business_hours}) میں کوئی جواب دے گا۔ " + _CONTACT["urdu"],
    },
}


class Handoff(BaseModel):
    enabled: bool = True
    keywords: list[str] = Field(
        default_factory=lambda: ["human", "agent", "representative", "insaan", "banda", "complaint"]
    )
    # Below this top vector similarity, the bot does not answer; it hands off.
    min_retrieval_score: float = 0.30
    human_contact: str = ""  # shown to the customer, e.g. "+92 300 1234567"
    human_whatsapp: str = ""  # optional: Twilio forwards handoffs here, e.g. "whatsapp:+923001234567"
    business_hours: str = "Mon-Sat 9am-6pm PKT"
    # Handoff replies by situation and language. {business_hours} and {human_contact} are filled in.
    # Situations: "uncertain" (not in the docs / model unsure), "requested" (asked for a person),
    # "topic" (a never-answer topic). Entries a client leaves out use HANDOFF_DEFAULTS.
    messages: dict[str, dict[str, str]] = Field(default_factory=lambda: copy.deepcopy(HANDOFF_DEFAULTS))

    @model_validator(mode="before")
    @classmethod
    def _single_message_string(cls, data):
        # Accept the older single English `message` string as the "uncertain" reply.
        if isinstance(data, dict) and isinstance(data.get("message"), str):
            data = dict(data)
            msg = data.pop("message")
            msgs = copy.deepcopy(data.get("messages") or HANDOFF_DEFAULTS)
            msgs.setdefault("uncertain", {})["english"] = msg
            data["messages"] = msgs
        return data


class Topics(BaseModel):
    allowed: list[str] = Field(default_factory=list)
    never_answer: list[str] = Field(
        default_factory=lambda: ["refunds", "legal advice", "medical advice"]
    )


class Retrieval(BaseModel):
    chunk_size: int = 900
    chunk_overlap: int = 150
    top_k: int = 6
    vector_weight: float = 1.0
    keyword_weight: float = 1.0


class Cag(BaseModel):
    """Progressive disclosure over four shelves (docs/PROGRESSIVE-DISCLOSURE.md):
    core documents and a library catalog ride in the prompt-cached system prompt; search hits
    and documents the model asks to open ride in the user turn.

    mode "full": the whole corpus is the core shelf (small businesses: the model reads
    everything, cached). mode "tiered": pinned docs are the core shelf, every other document is
    one catalog line, RAG finds passages and the model may open a listed document (large
    businesses: no lost-in-the-middle over 100k tokens). "auto" picks by corpus size."""
    enabled: bool = True
    mode: Literal["auto", "full", "tiered"] = "auto"
    # auto -> full when the whole corpus fits under this many tokens.
    full_max_tokens: int = 30000
    # Glob patterns over doc paths (e.g. "faq*.md") or scraped page URLs ("*/faq*"). Tiered mode.
    pinned: list[str] = Field(default_factory=lambda: ["faq*"])
    # Hard cap on pinned (core shelf) text in tiered mode. Pins over the cap are dropped
    # (in pin order) with a warning; they stay in the catalog and in search.
    max_tokens: int = 12000
    # Tiered mode: one line per uncached document (id, title, headings), at most this big.
    catalog_max_tokens: int = 2500
    # Tiered mode: the model may ask for listed documents; one extra model call when it does.
    open_documents: bool = True
    open_max_tokens: int = 6000  # opened text per turn; a long document sends its best paragraphs
    # Prompt-cache lifetime. WhatsApp customers often reply more than 5 minutes apart: with
    # "5m" most turns would re-write the cache (1.25x input price) instead of reading it (0.1x).
    # "1h" writes cost 2x but are rare.
    cache_ttl: Literal["5m", "1h"] = "1h"


MODEL_ALIASES = {
    "haiku": "claude-haiku-5-5", "claude-haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5", "claude-sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5", "claude-opus": "claude-opus-5-5",
}


class Models(BaseModel):
    small: str = "claude-sonnet-5-5"
    large: str = "claude-sonnet-5-5"
    # Escalate to the large model when the question is long or multi-part.
    escalate_over_chars: int = 280

    @field_validator("small", "large", mode="before")
    @classmethod
    def _full_model_id(cls, v):
        """'claude-haiku' / 'sonnet' typed in the builder -> a real model id. A short name is
        not a valid API model, so without this every call to it fails."""
        s = str(v or "").strip()
        return MODEL_ALIASES.get(s.lower(), s) or "claude-sonnet-5-5"


class Profile(BaseModel):
    """What the owner told us at onboarding (onboarding.py). Labels, not logic: the defaults
    they implied were already written into the other sections when the client was created."""
    industry: str = ""  # an onboarding.INDUSTRIES id
    company_size: str = ""
    country: str = ""
    monthly_messages: str = ""
    # Message types for this industry; the labels a decision model would sort messages into.
    intents: list[str] = Field(default_factory=list)


class DeciderSettings(BaseModel):
    """A decision model (typed answers, no prose) beside Claude: harness/decider.py.
    Off by default; "typesafe" needs `uv sync --extra jev` and the key in .env."""
    provider: Literal["off", "typesafe"] = "off"
    model: str = "jev-latest"  # or a pinned version such as "jev-1.13.0"
    # Credentials are env-var NAMES, never values.
    api_key_env: str = "TYPESAFE_API_KEY"
    # Seconds for the whole call, retries included. A decision slower than the step it
    # replaces is not worth waiting for: callers keep the rule-based path on DecisionError.
    timeout_s: float = 3.0


class Budget(BaseModel):
    daily_usd: float = 5.0
    per_user_messages_per_minute: int = 8


class TwilioWhatsApp(BaseModel):
    enabled: bool = False
    # Credentials are env-var NAMES, never values.
    account_sid_env: str = "TWILIO_ACCOUNT_SID"
    auth_token_env: str = "TWILIO_AUTH_TOKEN"
    from_number_env: str = "TWILIO_WHATSAPP_FROM"  # e.g. whatsapp:+14155238886
    validate_signature: bool = True


class BaileysWhatsApp(BaseModel):
    """WhatsApp through the Baileys bridge (bridge/). Its session id is the client_id."""
    enabled: bool = False
    # Only these numbers get replies ("0300...", "+92 300...", "92300..."). Empty = everyone.
    allow_from: list[str] = Field(default_factory=list)
    # When the owner types in a chat from the linked phone, the bot stays quiet there this long.
    owner_pause_minutes: int = 30


class Channels(BaseModel):
    whatsapp: TwilioWhatsApp = Field(default_factory=TwilioWhatsApp)
    baileys: BaileysWhatsApp = Field(default_factory=BaileysWhatsApp)


class Evals(BaseModel):
    min_hit_at_k: float = 0.8
    min_refusal_accuracy: float = 0.9
    min_faithfulness: float = 0.85


class JsonSource(BaseModel):
    """A site's JSON API (content its pages load with JavaScript), saved into the knowledge
    base on every Build as docs/web/json-<name>.md. For data that changes slowly."""
    name: str
    url: str
    title: str = ""
    item_title: str = ""  # field used as each item's heading (default: title/name/question)
    drop: list[str] = Field(default_factory=list)  # extra field names to leave out


class LiveSource(JsonSource):
    """A JSON API fetched while answering, when the question uses one of `keywords`.
    For data that changes by the hour (showtimes, stock): never stale, costs one request."""
    keywords: list[str] = Field(default_factory=list)
    max_chars: int = 8000
    cache_seconds: int = 300


class ClientConfig(BaseModel):
    client_id: str
    identity: Identity
    profile: Profile = Field(default_factory=Profile)
    languages: list[str] = Field(default_factory=lambda: ["english", "urdu", "roman_urdu"])
    force_language: str | None = None
    system_prompt_extra: str = ""
    cite_sources_in_reply: bool = False
    topics: Topics = Field(default_factory=Topics)
    handoff: Handoff = Field(default_factory=Handoff)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    cag: Cag = Field(default_factory=Cag)
    models: Models = Field(default_factory=Models)
    decider: DeciderSettings = Field(default_factory=DeciderSettings)
    budget: Budget = Field(default_factory=Budget)
    channels: Channels = Field(default_factory=Channels)
    evals: Evals = Field(default_factory=Evals)
    start_urls: list[str] = Field(default_factory=list)
    json_sources: list[JsonSource] = Field(default_factory=list)
    live_sources: list[LiveSource] = Field(default_factory=list)
    # How PDFs are read: "layout" (Docling: headings, tables as one sentence per row) or
    # "plain" (pypdf text). Unset: layout when the `layout` extra is installed, else plain.
    pdf_parser: Literal["layout", "plain"] | None = None
    # Force how some documents are chunked, by glob over the doc path, file name or page URL:
    # {"*price-list*": "table"}. Documents not listed are detected by shape (chunker.doc_type).
    doc_types: dict[str, Literal["faq", "table", "list", "text"]] = Field(default_factory=dict)

    @field_validator("client_id")
    @classmethod
    def _valid_id(cls, v: str) -> str:
        if not CLIENT_ID_RE.match(v):
            raise ValueError("client_id must be lowercase letters, digits and dashes (2-41 chars)")
        return v

    @property
    def dir(self) -> Path:
        return CLIENTS_DIR / self.client_id

    @property
    def docs_dir(self) -> Path:
        return self.dir / "docs"

    @property
    def evals_path(self) -> Path:
        return self.dir / "evals" / "evals.jsonl"


def client_dir(client_id: str) -> Path:
    if not CLIENT_ID_RE.match(client_id):
        raise ValueError(f"invalid client id: {client_id!r}")
    return CLIENTS_DIR / client_id


def load_client(client_id: str) -> ClientConfig:
    path = client_dir(client_id) / "client.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no client.yaml for {client_id!r} at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw["client_id"] = client_id
    return ClientConfig.model_validate(raw)


def save_client(cfg: ClientConfig) -> None:
    cfg.dir.mkdir(parents=True, exist_ok=True)
    data = cfg.model_dump(mode="json", exclude={"client_id"})
    (cfg.dir / "client.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def list_clients() -> list[str]:
    if not CLIENTS_DIR.exists():
        return []
    return sorted(p.name for p in CLIENTS_DIR.iterdir() if (p / "client.yaml").exists())


def new_client(client_id: str, company_name: str, **identity) -> ClientConfig:
    d = client_dir(client_id)
    if (d / "client.yaml").exists():
        raise FileExistsError(f"client {client_id!r} already exists")
    for sub in ("docs", "evals", "prompts"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    cfg = ClientConfig(client_id=client_id, identity=Identity(company_name=company_name, **identity))
    save_client(cfg)
    if not cfg.evals_path.exists():
        cfg.evals_path.write_text("", encoding="utf-8")
    return cfg

"""The bot harness: one customer turn in, one grounded reply (or a handoff) out.

Order of checks, cheapest first:
  rate limit -> daily budget -> greeting -> explicit human request -> never-answer topic
  -> retrieval -> confidence floor -> model (small, escalate to large) -> model says
  unanswerable / low confidence -> invented numbers check -> reply.
Every turn is traced.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..cag import load_cached_knowledge, open_documents
from ..config import HANDOFF_DEFAULTS, ClientConfig

# Confidence floor band: below the client's floor but within NEAR_MISS of it, the model still
# gets the sources and decides; under HARD_FLOOR nothing relevant was found and we hand off
# without spending a model call.
NEAR_MISS = 0.15
HARD_FLOOR = 0.20
# Reranker thresholds (English), from the liberty-books golden set: answerable questions scored
# 0.0027-0.9999, off-topic ones 0.0000-0.0011. At or above RERANK_SURE the model answers even if
# similarity is low; below RERANK_NONE nothing relevant was found (hand off, no model call); in
# between, the similarity rule decides.
RERANK_SURE = 0.02
RERANK_NONE = 0.001
# Questions about the business ("where are you located?") are searched with its name added
# (retrieval.business_query), and the name is in every chunk, so they score higher everywhere.
# Measured on karpov-chess-club + liberty-books: such questions the docs answer scored 0.55-0.9998;
# unrelated ones 0.005-0.97 ("can you help with my homework?"). The bar sits below every answerable
# one: a wrongly handed-off "where are you located?" costs far more than one model call that ends
# in "not in our documents" (the model still refuses and the grounding check still applies).
RERANK_ABOUT_US = 0.3
# Full mode (whole corpus cached): this many search hits are repeated beside the question.
FULL_MODE_FOCUS = 3

from .live import live_block  # noqa: E402

# Words that point back at something said earlier (English, Roman Urdu, Urdu).
_REFERS_BACK = {"it", "its", "that", "this", "these", "those", "they", "them", "their", "he", "she",
                "his", "her", "him", "same", "one", "uska", "iska", "unka", "iski", "uski", "woh", "wo",
                "yeh", "ye", "isko", "usko", "اس", "اسکا", "اسکی", "وہ", "یہ"}


def search_query(question: str, history: list[dict]) -> str:
    """What to search for. A follow-up ("who wrote it?", "and the price?") is searched together
    with the customer's previous question; a new topic is searched on its own."""
    prev = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
    if not prev:
        return question
    words = set(re.findall(r"[\w']+", question.lower()))
    if words & _REFERS_BACK or len(content_terms(question)) <= 3:
        return f"{prev} {question}"
    return question
from ..text import content_terms
from ..interfaces import Chunk, Hit
from ..retrieval import business_query, retrieve
from ..store import SqliteStore, get_store
from . import guardrails as g
from .llm import cost_usd, get_llm
from .prompts import OPENED_HEADING, PROMPT_VERSION, format_sources, system_prompt, user_turn

log = logging.getLogger("worktown.harness")
_limiter = g.RateLimiter()

GREETING_REPLY = {
    "english": "Hi! Welcome to {company}. I'm {bot}. How can I help you today?",
    "roman_urdu": "Assalam o alaikum! {company} mein khush aamdeed. Main {bot} hoon. "
                  "Main aap ki kya madad kar sakta hoon?",
    "urdu": "السلام علیکم! {company} میں خوش آمدید۔ میں {bot} ہوں۔ میں آپ کی کیا مدد کر سکتا ہوں؟",
}
# The greeting never says "virtual assistant" (the owner's choice). A bot that keeps the default
# name ("Assistant") does not introduce itself at all: "I'm Assistant" reads like a bug.
# (config.Identity.named decides which table is used.)
GREETING_REPLY_UNNAMED = {
    "english": "Hi! Welcome to {company}. How can I help you today?",
    "roman_urdu": "Assalam o alaikum! {company} mein khush aamdeed. Main aap ki kya madad kar sakta hoon?",
    "urdu": "السلام علیکم! {company} میں خوش آمدید۔ میں آپ کی کیا مدد کر سکتا ہوں؟",
}
THANKS_REPLY = {
    "english": "You're welcome! Is there anything else I can help you with?",
    "roman_urdu": "Koi baat nahi! Aur kisi cheez mein madad chahiye to bataiye.",
    "urdu": "کوئی بات نہیں! کسی اور چیز میں مدد چاہیے تو بتائیے۔",
}
BUDGET_REPLY = "Thanks for your message. Our team will reply to you shortly."
RATE_REPLY = "You're sending messages quickly. Please wait a moment and try again."


@dataclass
class TurnResult:
    reply: str
    outcome: str
    handoff: bool
    language: str
    model: str = ""
    top_score: float = 0.0
    sources: list[dict] = field(default_factory=list)
    latency_ms: int = 0
    cost_usd: float = 0.0
    trace_id: int | None = None
    reason: str = ""
    route: str = ""  # "rag" | "cag" | "cag+rag", plus "+live", "+open"
    cached_sources: list[str] = field(default_factory=list)
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    mode: str = ""  # progressive disclosure: "full" | "tiered" | "off" (see cag.py)
    opened: list[str] = field(default_factory=list)  # shelf-4 documents the model asked to read


def _handoff_text(cfg: ClientConfig, kind: str, language: str) -> str:
    """Handoff reply for a situation ("uncertain" | "requested" | "topic") in the customer's language."""
    h = cfg.handoff
    msgs = h.messages.get(kind) or HANDOFF_DEFAULTS[kind]
    tpl = msgs.get(language) or msgs.get("english") or HANDOFF_DEFAULTS[kind]["english"]
    if not h.human_contact.strip():  # no contact set: drop "You can also reach us at ...", don't
        # say "our support line" (unless that sentence is the whole message: never send nothing)
        tpl = re.sub(r"[^.!?۔]*\{human_contact\}[^.!?۔]*[.!?۔]?", "", tpl).strip() or tpl
    # Plain replace, not str.format: a stray brace in a client's message must not crash a turn.
    return (tpl.replace("{business_hours}", h.business_hours or "business hours")
               .replace("{human_contact}", h.human_contact or "our support line").strip())


def _source_view(hits: list[Hit], cached: list[str] = (), used: list[int] = ()) -> list[dict]:
    """Trace view. n=0 rows are CAG (cached) documents; n>=1 are RAG hits."""
    rows = [{"n": 0, "source": s, "heading": "", "cached": True, "score": 0.0, "similarity": 0.0,
             "text": "", "used": 0 in used} for s in cached]
    rows += [{"n": i, "source": h.chunk.source, "heading": h.chunk.heading, "cached": False,
              "score": round(h.score, 4), "similarity": round(h.vector_score, 3),
              "text": h.chunk.text[:600], "used": i in used} for i, h in enumerate(hits, 1)]
    return rows


def _start_of_day_utc() -> float:
    now = datetime.now(timezone.utc)
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def answer_gate(cfg: ClientConfig, query: str, hits: list[Hit], cached, language: str,
                about_us: str | None) -> dict:
    """Should the model be asked at all? Used by run_turn and by the chunk review's test search
    (review.debug_search), so the review shows the decision the bot would really make."""
    top = max((h.vector_score for h in hits), default=0.0)
    # CAG docs are always in the model's context, so a meaningful word shared with a pinned
    # doc is enough evidence to let the model try (it can still refuse; grounding still
    # applies). Stopwords never count: "what is the capital of France" must stay below the floor.
    pinned_hit = bool(content_terms(query) & cached.terms)
    # Similarity is a weak signal (the right page often scores 0.45-0.55), so a near miss is
    # not a reason to skip the model: within NEAR_MISS of the floor the model sees the sources
    # and decides (it can still refuse, and the grounding check still blocks invented numbers).
    # Only clearly unrelated questions are handed off without a model call.
    floor = cfg.handoff.min_retrieval_score
    near_miss = top >= max(floor - NEAR_MISS, HARD_FLOOR)
    similarity_ok = top >= floor or pinned_hit or near_miss
    # Reranker relevance (0..1) is a far cleaner signal than embedding similarity, but the model
    # is English-only, so it decides confidence for English questions only (see rerank.py).
    rel = max((h.rerank_score for h in hits if h.rerank_score is not None), default=None)
    # Two or more meaningful words shared with a pinned doc (always in the model's context): let
    # the model decide even when the reranker sees nothing. The reranker misses paraphrases:
    # "Who should I email about a business partnership?" scored 0.0000 against a pinned contact
    # page that lists "For Business Development email at bd@..." (raffan-jiuce golden set).
    # One shared word is not enough ("help" is on most pages). The model can still refuse, and
    # the grounding check still applies.
    pinned_strong = len(content_terms(query) & cached.terms) >= 2
    if rel is not None and language == "english":
        if about_us:
            confident = rel >= RERANK_ABOUT_US or pinned_strong
        else:
            confident = rel >= RERANK_SURE or (rel >= RERANK_NONE and similarity_ok) or pinned_strong
    else:
        confident = similarity_ok
    return {"confident": confident, "top": top, "rerank": rel, "similarity_ok": similarity_ok,
            "pinned_strong": pinned_strong, "about_us": bool(about_us)}


def select_passages(hits: list[Hit], cached, language: str, rel: float | None) -> list[Hit]:
    """The search hits that go beside the question (shelf 3). rel: the best reranker score, or
    None when the reranker is off. Shared with review.debug_search, like answer_gate."""
    if cached.mode == "full":
        # Every document is already in <cached_knowledge>. The best hits are repeated beside the
        # question as focus passages: a fact deep inside a long prompt is found less reliably
        # than one next to the question. Few of them: they are uncached tokens on every turn.
        hits = hits[:FULL_MODE_FOCUS]
    else:
        # Pinned chunks count for the confidence floor above, but are not repeated in <sources>.
        hits = [h for h in hits if h.chunk.source not in cached.sources]
    # Chunks the reranker found unrelated are not sent: next to four product listings, the
    # liberty-books returns policy (pinned) was refused 4 times in 4 for "Can I return a book I
    # bought in a sale?"; without them it was answered every time. (English only, like the gate.)
    if rel is not None and language == "english":
        hits = [h for h in hits if h.rerank_score is None or h.rerank_score >= RERANK_NONE]
    return hits


def run_turn(cfg: ClientConfig, question: str, *, user_ref: str = "local", channel: str = "test",
             store: SqliteStore | None = None, llm=None, embedder=None,
             record: bool = True) -> TurnResult:
    t0 = time.perf_counter()
    store = store or get_store()
    tenant = cfg.client_id
    question = question.strip()[:2000]
    language = g.detect_language(question)
    hits: list[Hit] = []

    def finish(res: TurnResult, in_tok: int = 0, out_tok: int = 0) -> TurnResult:
        res.latency_ms = int((time.perf_counter() - t0) * 1000)
        res.sources = res.sources or _source_view(hits)
        if record:
            store.add_message(tenant, user_ref, "user", question)
            store.add_message(tenant, user_ref, "assistant", res.reply)
            res.trace_id = store.add_trace(
                tenant_id=tenant, channel=channel, user_ref=user_ref, question=question,
                answer=res.reply, outcome=res.outcome, language=res.language, model=res.model or "-",
                prompt_version=PROMPT_VERSION, top_score=res.top_score, chunks=res.sources,
                latency_ms=res.latency_ms, input_tokens=in_tok, output_tokens=out_tok,
                cost_usd=res.cost_usd)
        return res

    # 1. Abuse and spend limits.
    if not _limiter.allow(f"{tenant}:{user_ref}", cfg.budget.per_user_messages_per_minute):
        return finish(TurnResult(RATE_REPLY, "rate_limited", False, language))
    if store.spend_since(tenant, _start_of_day_utc()) >= cfg.budget.daily_usd:
        log.warning("daily budget reached for %s", tenant)
        return finish(TurnResult(BUDGET_REPLY, "budget_exceeded", True, language))

    # 2. Cheap deterministic routes.
    lang_out = cfg.force_language or language
    if g.is_greeting(question):
        if g.is_thanks(question):
            reply = THANKS_REPLY.get(lang_out, THANKS_REPLY["english"])
        else:
            bot = cfg.identity.bot_name.strip()
            table = GREETING_REPLY if cfg.identity.named else GREETING_REPLY_UNNAMED
            tpl = table.get(lang_out, table["english"])
            # Plain replace, not str.format: a brace in a company name must not crash a turn.
            reply = tpl.replace("{company}", cfg.identity.company_name.strip()).replace("{bot}", bot)
        return finish(TurnResult(reply, "greeting", False, language))
    if cfg.handoff.enabled and g.wants_human(question, cfg.handoff.keywords):
        return finish(TurnResult(_handoff_text(cfg, "requested", lang_out), "handoff_requested", True, language))
    topic = g.blocked_topic(question, cfg.topics.never_answer)
    if topic:
        return finish(TurnResult(_handoff_text(cfg, "topic", lang_out), "blocked_topic", True, language, reason=topic))

    # 3. Retrieval + confidence floor. Follow-ups ("who wrote it?") are searched together with
    #    the previous question: on their own they match nothing.
    cached = load_cached_knowledge(cfg)
    history = store.history(tenant, user_ref) if record else []
    query = search_query(question, history)
    # "where are you located?" is about the business: searched with its name (see business_query).
    about_us = business_query(query, cfg.identity.company_name)
    hits = retrieve(cfg, query, store=store, embedder=embedder, named_query=about_us)
    gate = answer_gate(cfg, query, hits, cached, language, about_us)
    top, rel, confident = gate["top"], gate["rerank"], gate["confident"]
    # Live data (showtimes, stock) fetched now for questions that ask for it: it is evidence
    # in its own right, so it lets the model answer even when the knowledge base has nothing.
    live = live_block(cfg, question) if cfg.live_sources else ""
    # "i want a meeting" / "call me back" that the docs can't answer: a request for a person, so
    # the customer hears "Sure, I've passed your chat to our team", not "I'm not certain".
    meeting = g.wants_meeting(question)
    # (Catalog lines count as words the model can see: cached.terms includes them, so a question
    # naming a catalog document - "Do you sell Quran Kareem?" -> "[d10] Quran Kareem" - passes
    # pinned_strong above even when search ranks other pages first; the model may then open it.)
    if not live and (not hits or not confident) and meeting:
        return finish(TurnResult(_handoff_text(cfg, "requested", lang_out), "handoff_requested", True, language,
                                 top_score=top, reason="asked for a meeting or call"))
    if not live and (not hits or not confident):
        return finish(TurnResult(_handoff_text(cfg, "uncertain", lang_out), "handoff_low_retrieval", True, language,
                                 top_score=top, reason=f"top similarity {top:.2f}",
                                 route="cag+rag" if cached else "rag",
                                 cached_sources=list(cached.sources), mode=cached.mode))

    # 4. Context, by shelf (cag.py): shelves 0-2 ride in the cached system prompt; shelf 3 (the
    #    search hits) rides in the user turn.
    hits = select_passages(hits, cached, language, rel)
    route = ("cag+rag" if hits else "cag") if cached else "rag"
    if live:
        route += "+live"
    system = system_prompt(cfg, cached)  # unchanged by live data: it rides in the user turn

    # 5. Model: small first; escalate long / multi-part questions.
    llm = llm or get_llm()
    multi_part = question.count("?") > 1 or len(question) > cfg.models.escalate_over_chars
    model = cfg.models.large if multi_part else cfg.models.small
    ttl = cfg.cag.cache_ttl

    # Every model call of this turn adds here: an error on a later call must not lose the cost of
    # an earlier one (the daily budget reads these), and traces record all calls' tokens.
    tally = {"usd": 0.0, "in": 0, "out": 0, "read": 0, "write": 0}

    def ask(model: str, hits: list[Hit]):
        sources = format_sources(hits, focus=cached.mode == "full" and bool(hits))
        if live:  # first, so the freshest facts lead; still inside <sources> = data, never instructions
            sources = sources.replace("<sources>\n", "<sources>\n" + live + "\n", 1)
        r = llm.answer(model=model, system=system, context=user_turn(
            sources, question, language, cfg.force_language), history=history,
            question=question, language=lang_out, cache_ttl=ttl)
        tally["usd"] += cost_usd(r.model or model, r.input_tokens, r.output_tokens, r.cache_read_tokens,
                                 r.cache_write_tokens, ttl)
        tally["in"] += r.input_tokens
        tally["out"] += r.output_tokens
        tally["read"] += r.cache_read_tokens
        tally["write"] += r.cache_write_tokens
        return r

    opened: list[str] = []
    try:
        r = ask(model, hits)
        # Shelf 4: the passages were not enough, but the model named catalog documents that
        # cover the question. One more call with their text (same model, same cached prefix).
        if (not r.answerable and r.open_documents and cached.library and cfg.cag.open_documents
                and not r.refused):
            docs = open_documents(cached, r.open_documents, query, cfg.cag.open_max_tokens)
            if docs:
                opened = [d.source for d, _ in docs]
                extra = [Hit(chunk=Chunk(tenant_id=tenant, source=d.source, title=d.title,
                                         heading=OPENED_HEADING, text=text, ordinal=0,
                                         content_hash=f"open:{d.id}"), score=0.0)
                         for d, text in docs]
                hits = hits + extra
                route += "+open"
                r = ask(model, hits)
        # One escalation if the small model could not answer but retrieval was strong.
        # (Skipped when both slots are the same model: asking it twice only doubles cost and wait,
        # and after an open: three calls for one message is too slow for chat.)
        if (not opened and model == cfg.models.small and cfg.models.large != cfg.models.small
                and not r.answerable and top >= cfg.handoff.min_retrieval_score + 0.15):
            model = cfg.models.large
            r = ask(model, hits)
    except Exception as e:  # network / API errors must never leave a customer hanging
        log.exception("llm call failed for %s", tenant)
        return finish(TurnResult(_handoff_text(cfg, "uncertain", lang_out), "error", True, language, top_score=top,
                                 reason=type(e).__name__, mode=cached.mode, cost_usd=tally["usd"],
                                 cache_read_tokens=tally["read"], cache_write_tokens=tally["write"],
                                 opened=opened), tally["in"], tally["out"])

    res = TurnResult("", "answered", False, language, model=r.model or model, top_score=top,
                     cost_usd=tally["usd"], route=route, cached_sources=list(cached.sources),
                     cache_read_tokens=tally["read"], cache_write_tokens=tally["write"],
                     mode=cached.mode, opened=opened)
    res.sources = _source_view(hits, cached.sources, r.used_sources)
    if r.refused or not r.answerable or r.confidence < 0.5:
        if meeting and not r.refused:
            res.reply, res.outcome, res.handoff = _handoff_text(cfg, "requested", lang_out), "handoff_requested", True
            res.reason = "asked for a meeting or call"
            return finish(res, tally["in"], tally["out"])
        res.reply, res.outcome, res.handoff = _handoff_text(cfg, "uncertain", lang_out), "handoff_unanswerable", True
        res.reason = "refused" if r.refused else f"model confidence {r.confidence:.2f}"
        return finish(res, tally["in"], tally["out"])

    # 6. Post-check: no numbers that are not in the cached docs or sources (prices, fees, timings).
    grounding = cached.text + "\n" + "\n".join(h.chunk.text for h in hits) + "\n" + live
    bad = g.ungrounded_numbers(r.answer, grounding)
    if bad:
        res.reply, res.outcome, res.handoff = _handoff_text(cfg, "uncertain", lang_out), "handoff_ungrounded", True
        res.reason = f"numbers not in sources: {', '.join(bad[:5])}"
        return finish(res, tally["in"], tally["out"])

    reply = r.answer
    if cfg.cite_sources_in_reply:
        names = [s["source"] for s in res.sources if s.get("used")] or [s["source"] for s in res.sources[:1]]
        reply += "\n\nSource: " + ", ".join(sorted({re.sub(r"^https?://", "", n) for n in names})[:2])
    res.reply = reply
    return finish(res, tally["in"], tally["out"])

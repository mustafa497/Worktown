"""FastAPI app: builder API for the web UI + the Twilio WhatsApp webhook."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Iterator

from dotenv import load_dotenv

load_dotenv()

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from .. import config as C  # noqa: E402
from .. import onboarding  # noqa: E402
from ..cag import load_cached_knowledge, suggest_pins  # noqa: E402
from ..channels import baileys_bridge  # noqa: E402
from ..channels import twilio_whatsapp as wa  # noqa: E402
from ..evals import run_evals, save_report  # noqa: E402
from ..harness.harness import run_turn  # noqa: E402
from ..ingest.loaders import SUPPORTED  # noqa: E402
from ..ingest.pipeline import project_2d, run_ingest  # noqa: E402
from ..ingest.scraper import crawl  # noqa: E402
from ..store import get_store  # noqa: E402

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
log = logging.getLogger("worktown.api")
MAX_UPLOAD = 25 * 1024 * 1024

app = FastAPI(title="Worktown", version="0.1.0")
app.include_router(baileys_bridge.router)  # WhatsApp via the Baileys bridge (bridge/)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("WORKTOWN_CORS", "http://localhost:3000").split(",")],
    allow_methods=["*"], allow_headers=["*"],
)


def admin(request: Request) -> None:
    """Optional shared-secret guard for the builder API (set WORKTOWN_ADMIN_TOKEN)."""
    want = os.environ.get("WORKTOWN_ADMIN_TOKEN")
    if not want:
        return
    got = request.headers.get("x-admin-token") or request.query_params.get("token")
    if got != want:
        raise HTTPException(401, "admin token required")


def _cfg(client_id: str) -> C.ClientConfig:
    try:
        return C.load_client(client_id)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(404, str(e)) from e


def _sse(events: Iterator[dict]) -> StreamingResponse:
    def gen():
        try:
            for ev in events:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        except Exception as e:  # surface failures to the UI instead of a dead stream
            log.exception("stream failed")
            yield f"data: {json.dumps({'stage': 'fatal', 'reason': str(e)[:300]})}\n\n"
        yield "event: end\ndata: {}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _whatsapp_status(cfg: C.ClientConfig) -> dict:
    w = cfg.channels.whatsapp
    missing = [n for n in (w.account_sid_env, w.auth_token_env, w.from_number_env) if not os.environ.get(n)]
    base = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
    return {"enabled": w.enabled, "missing_env": missing, "ready": w.enabled and not missing,
            "webhook_url": f"{base or '<PUBLIC_BASE_URL>'}/channels/whatsapp/{cfg.client_id}",
            "from_number": os.environ.get(w.from_number_env, "")}


@app.get("/health")
def health() -> dict:
    # Tell the builder which answer engine is live, so offline-mode replies are not mistaken for bugs.
    if os.environ.get("WORKTOWN_LLM") == "fake":
        llm = "offline"
    elif os.environ.get("ANTHROPIC_API_KEY"):
        llm = "claude"
    else:
        llm = "no_key"
    return {"ok": True, "llm": llm}


# ---------------------------------------------------------------- clients
class NewClient(BaseModel):
    client_id: str
    company_name: str
    bot_name: str = "Assistant"
    tone: str = "warm, concise, professional"
    description: str = ""
    # Onboarding (onboarding.py); all optional, so the short form still works.
    industry: str = ""
    company_size: str = ""
    country: str = ""
    monthly_messages: str = ""
    answers: dict[str, str] = {}


@app.get("/api/onboarding", dependencies=[Depends(admin)])
def onboarding_options() -> dict:
    return onboarding.options()


@app.get("/api/clients", dependencies=[Depends(admin)])
def clients() -> list[dict]:
    store = get_store()
    out = []
    for cid in C.list_clients():
        try:
            cfg = C.load_client(cid)
        except Exception as e:
            out.append({"client_id": cid, "error": str(e)})
            continue
        out.append({"client_id": cid, "company_name": cfg.identity.company_name,
                    "bot_name": cfg.identity.bot_name, **store.stats(cid),
                    "whatsapp": _whatsapp_status(cfg)["ready"]})
    return out


@app.post("/api/clients", dependencies=[Depends(admin)])
def create_client(body: NewClient) -> dict:
    cid = re.sub(r"[^a-z0-9-]+", "-", body.client_id.lower()).strip("-")
    try:
        cfg = C.new_client(cid, body.company_name, bot_name=body.bot_name, tone=body.tone,
                           description=body.description)
    except FileExistsError as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    if body.industry or body.answers or body.country or body.monthly_messages or body.company_size:
        onboarding.apply_intake(cfg, onboarding.Intake(
            industry=body.industry or "other", company_size=body.company_size, country=body.country,
            monthly_messages=body.monthly_messages,
            answers={k: v for k, v in body.answers.items() if isinstance(v, str)}))
        C.save_client(cfg)
    return {"client_id": cfg.client_id}


@app.get("/api/clients/{client_id}", dependencies=[Depends(admin)])
def get_client(client_id: str) -> dict:
    cfg = _cfg(client_id)
    store = get_store()
    return {"config": cfg.model_dump(mode="json"), "stats": store.stats(client_id),
            "sources": store.sources(client_id), "whatsapp": _whatsapp_status(cfg)}


EDITABLE = {"identity", "profile", "languages", "force_language", "system_prompt_extra", "cite_sources_in_reply",
            "topics", "handoff", "retrieval", "cag", "models", "budget", "channels", "evals",
            "start_urls"}


@app.put("/api/clients/{client_id}/config", dependencies=[Depends(admin)])
def update_config(client_id: str, patch: dict[str, Any]) -> dict:
    cfg = _cfg(client_id)
    data = cfg.model_dump(mode="json")
    for k, v in patch.items():
        if k not in EDITABLE:
            raise HTTPException(422, f"field {k!r} is not editable")
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            merged = {**data[k], **v}
            # one level deeper for channels.whatsapp
            for kk, vv in v.items():
                if isinstance(vv, dict) and isinstance(data[k].get(kk), dict):
                    merged[kk] = {**data[k][kk], **vv}
            data[k] = merged
        else:
            data[k] = v
    try:
        new = C.ClientConfig.model_validate(data)
    except Exception as e:
        raise HTTPException(422, str(e)) from e
    C.save_client(new)
    return {"config": new.model_dump(mode="json"), "whatsapp": _whatsapp_status(new)}


# ---------------------------------------------------------------- 01 raw data
def _safe_doc_path(cfg: C.ClientConfig, rel: str) -> Path:
    p = (cfg.docs_dir / rel).resolve()
    if cfg.docs_dir.resolve() not in p.parents:
        raise HTTPException(400, "bad path")
    return p


@app.get("/api/clients/{client_id}/files", dependencies=[Depends(admin)])
def list_files(client_id: str) -> list[dict]:
    cfg = _cfg(client_id)
    if not cfg.docs_dir.exists():
        return []
    return [{"path": p.relative_to(cfg.docs_dir).as_posix(), "bytes": p.stat().st_size,
             "kind": "web" if p.parent.name == "web" else p.suffix.lstrip(".").lower()}
            for p in sorted(cfg.docs_dir.rglob("*")) if p.is_file() and p.suffix.lower() in SUPPORTED]


@app.post("/api/clients/{client_id}/files", dependencies=[Depends(admin)])
async def upload_files(client_id: str, files: list[UploadFile] = File(...)) -> dict:
    cfg = _cfg(client_id)
    cfg.docs_dir.mkdir(parents=True, exist_ok=True)
    saved, rejected = [], []
    for f in files:
        name = Path(f.filename or "").name
        name = re.sub(r"[^\w.\- ]+", "_", name).strip() or "upload"
        if Path(name).suffix.lower() not in SUPPORTED:
            rejected.append({"name": name, "reason": "unsupported type"})
            continue
        data = await f.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            rejected.append({"name": name, "reason": "larger than 25 MB"})
            continue
        (cfg.docs_dir / name).write_bytes(data)
        saved.append({"path": name, "bytes": len(data)})
    return {"saved": saved, "rejected": rejected}


@app.delete("/api/clients/{client_id}/files/{rel:path}", dependencies=[Depends(admin)])
def delete_file(client_id: str, rel: str) -> dict:
    cfg = _cfg(client_id)
    p = _safe_doc_path(cfg, rel)
    if not p.exists():
        raise HTTPException(404, "not found")
    p.unlink()
    return {"deleted": rel}


@app.get("/api/clients/{client_id}/scrape", dependencies=[Depends(admin)])
def scrape(client_id: str, url: str, max_pages: int = 25, max_depth: int = 2) -> StreamingResponse:
    cfg = _cfg(client_id)
    max_pages = max(1, min(max_pages, 200))
    max_depth = max(0, min(max_depth, 4))
    if url not in cfg.start_urls:
        cfg.start_urls.append(url)
        C.save_client(cfg)

    def events():
        for ev in crawl(url, cfg.docs_dir / "web", max_pages=max_pages, max_depth=max_depth):
            yield {"stage": f"scrape_{ev.kind}", "url": ev.url, "title": ev.title, "chars": ev.chars,
                   "path": ev.path, "reason": ev.reason}

    return _sse(events())


# ---------------------------------------------------------------- 02 embed
@app.get("/api/clients/{client_id}/build", dependencies=[Depends(admin)])
def build(client_id: str) -> StreamingResponse:
    return _sse(run_ingest(_cfg(client_id)))


@app.get("/api/clients/{client_id}/points", dependencies=[Depends(admin)])
def points(client_id: str) -> list[dict]:
    _cfg(client_id)
    import numpy as np

    sample = get_store().sample_chunks(client_id, limit=400)
    if not sample:
        return []
    pts = project_2d(np.vstack([s["vector"] for s in sample]))
    cached = set(load_cached_knowledge(_cfg(client_id)).sources)
    return [{"id": s["id"], "source": s["source"], "heading": s["heading"], "preview": s["preview"],
             "cached": s["source"] in cached,
             "x": round(float(p[0]), 4), "y": round(float(p[1]), 4)} for s, p in zip(sample, pts)]


@app.get("/api/clients/{client_id}/cag", dependencies=[Depends(admin)])
def cag_status(client_id: str) -> dict:
    """What is pinned in the cached prompt, and what traces suggest pinning next."""
    cfg = _cfg(client_id)
    ck = load_cached_knowledge(cfg)
    return {"enabled": cfg.cag.enabled, "pinned": cfg.cag.pinned, "cap": cfg.cag.max_tokens,
            "mode": ck.mode, "corpus_tokens": ck.corpus_tokens, "full_max_tokens": cfg.cag.full_max_tokens,
            "catalog": [{"id": d.id, "source": d.source, "title": d.title, "tokens": d.tokens}
                        for d in ck.library.values()],
            "cached_sources": ck.sources, "tokens": ck.tokens, "dropped": ck.dropped,
            "warnings": ck.warnings, "suggestions": suggest_pins(get_store(), client_id)}


# ---------------------------------------------------------------- chunk review
class ChunkSearchIn(BaseModel):
    question: str


class ChunkOverrideIn(BaseModel):
    action: str  # "edit" | "exclude"
    text: str = ""
    note: str = ""


@app.get("/api/clients/{client_id}/chunks", dependencies=[Depends(admin)])
def chunks(client_id: str, source: str | None = None, flagged: bool = False) -> dict:
    """Every chunk by source (flagged sources first), with flags and overrides (review.py)."""
    from ..review import list_chunks

    return list_chunks(_cfg(client_id), get_store(), source=source, flagged_only=flagged)


@app.post("/api/clients/{client_id}/chunks/search", dependencies=[Depends(admin)])
def chunks_search(client_id: str, body: ChunkSearchIn) -> dict:
    """The real retrieval path for one question: 12 candidates, RRF and reranker scores, and
    whether the answer gate would answer or hand off. No model call."""
    from ..review import debug_search

    if not body.question.strip():
        raise HTTPException(422, "question is empty")
    return debug_search(_cfg(client_id), body.question, store=get_store())


@app.put("/api/clients/{client_id}/chunks/{content_hash}", dependencies=[Depends(admin)])
def chunk_override(client_id: str, content_hash: str, body: ChunkOverrideIn) -> dict:
    from ..embed import get_embedder
    from ..review import set_override

    try:
        return set_override(_cfg(client_id), get_store(), get_embedder(), content_hash, body.action,
                            body.text, body.note)
    except KeyError as e:
        raise HTTPException(404, f"no chunk {content_hash}") from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.delete("/api/clients/{client_id}/chunks/{content_hash}/override", dependencies=[Depends(admin)])
def chunk_override_remove(client_id: str, content_hash: str) -> dict:
    """Forget an override; the original chunk returns to search on the next Build."""
    from ..review import remove_override

    if not remove_override(_cfg(client_id), content_hash):
        raise HTTPException(404, f"no override for {content_hash}")
    return {"removed": content_hash, "rebuild_needed": True}


# ---------------------------------------------------------------- 04 smart bot
class ChatIn(BaseModel):
    message: str
    user_ref: str = "builder-preview"


@app.post("/api/clients/{client_id}/chat", dependencies=[Depends(admin)])
def chat(client_id: str, body: ChatIn) -> dict:
    cfg = _cfg(client_id)
    if get_store().stats(client_id)["chunks"] == 0:
        raise HTTPException(409, "knowledge base is empty: add sources and run Embed first")
    res = run_turn(cfg, body.message, user_ref=body.user_ref, channel="preview")
    return res.__dict__


@app.get("/api/clients/{client_id}/traces", dependencies=[Depends(admin)])
def traces(client_id: str, limit: int = 50) -> list[dict]:
    _cfg(client_id)
    return get_store().traces(client_id, limit=min(limit, 200))


@app.post("/api/clients/{client_id}/evals/run", dependencies=[Depends(admin)])
def evals(client_id: str, generation: bool = True) -> dict:
    cfg = _cfg(client_id)
    rep = run_evals(cfg, with_generation=generation)
    path = save_report(cfg, rep)
    return {**rep.__dict__, "report_path": path.relative_to(C.ROOT).as_posix()}


@app.get("/api/clients/{client_id}/evals/stream", dependencies=[Depends(admin)])
def evals_stream(client_id: str, generation: bool = True) -> StreamingResponse:
    """The same eval, one event per question, for the live view in the builder."""
    from ..evals import iter_evals

    cfg = _cfg(client_id)

    def events():
        for ev in iter_evals(cfg, with_generation=generation):
            if ev["type"] == "report":
                rep = ev["report"]
                path = save_report(cfg, rep)
                yield {"type": "report", **rep.__dict__, "report_path": path.relative_to(C.ROOT).as_posix()}
            else:
                yield ev

    return _sse(events())


@app.get("/api/clients/{client_id}/evals/cases", dependencies=[Depends(admin)])
def eval_cases(client_id: str) -> list[dict]:
    from ..evals import load_cases

    return load_cases(_cfg(client_id).evals_path)


@app.post("/api/clients/{client_id}/evals/generate", dependencies=[Depends(admin)])
def eval_generate(client_id: str, n: int = 15, overwrite: bool = False) -> dict:
    """Starter golden set written by Claude from the company's documents."""
    from ..evalgen import generate_cases, write_cases

    cfg = _cfg(client_id)
    try:
        cases, spent = generate_cases(cfg, n=max(5, min(n, 30)))
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    written = write_cases(cfg, cases, overwrite=overwrite)
    return {"cases": cases, "written": written, "cost_usd": spent}


# ---------------------------------------------------------------- WhatsApp (Twilio)
@app.post("/channels/whatsapp/{client_id}")
async def whatsapp_webhook(client_id: str, request: Request, background: BackgroundTasks) -> Response:
    cfg = _cfg(client_id)
    if not cfg.channels.whatsapp.enabled:
        raise HTTPException(404, "whatsapp not enabled for this client")
    form = dict((await request.form()).items())
    base = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
    url = f"{base}{request.url.path}" if base else str(request.url)
    try:
        ok = wa.verify_signature(cfg.channels.whatsapp, url, form,
                                 request.headers.get("X-Twilio-Signature", ""))
    except wa.MissingCredentials as e:
        log.error("whatsapp webhook for %s: %s", client_id, e)
        raise HTTPException(503, "whatsapp credentials not configured") from e
    if not ok:
        log.warning("bad Twilio signature for %s (url used: %s)", client_id, url)
        raise HTTPException(403, "invalid signature")
    sid = form.get("MessageSid") or form.get("SmsMessageSid") or ""
    if sid and get_store().first_time_seen(f"twilio:{sid}"):
        background.add_task(wa.handle_inbound, cfg, form, run_turn, get_store())
    return Response(wa.EMPTY_TWIML, media_type="application/xml")

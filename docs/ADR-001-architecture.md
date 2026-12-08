# ADR-001: Worktown MVP architecture

Status: accepted · Date: 2026-11-21 · Amended 2026-11-21: CAG + RAG knowledge strategy

Worktown turns a company's existing documents and website into a grounded
customer-support bot on WhatsApp. The MVP mirrors the four stages on the
landing page: **Raw data → Embed → Define rules → Smart bot**.

A new client is configuration plus a document drop, never new code.

## Decisions

| Area | Choice | Why | Revisit when |
|---|---|---|---|
| Vector store | Embedded SQLite: FTS5 for keywords + float32 vectors in the same DB, cosine similarity in numpy | Zero install (no Docker/Postgres on dev box), one file per deployment, fine to ~200k chunks | >200k chunks, or more than one API replica → `PgVectorStore` behind the same `VectorStore` protocol |
| Orchestration | Plain Python + small Protocols | Least magic, easy for a junior to extend | Multi-step agent tools (bookings, order lookups) → consider LangGraph |
| LLM | Anthropic Claude: `claude-haiku-5-5` first, escalates to `claude-sonnet-5-5` on complex/low-confidence turns | Cheap by default, strong grounding behaviour | Per-client cost or quality data says otherwise |
| Embeddings | Local `fastembed`, `paraphrase-multilingual-MiniLM-L12-v2` (384-d) | Multilingual (EN/UR/Roman Urdu), free, documents are not sent out to be embedded | Retrieval evals below threshold → try `multilingual-e5-large` or a hosted embedder |
| Channel | WhatsApp via **Twilio** (webhook + `X-Twilio-Signature` validation, reply through REST API in background) | Fast sandbox testing, no Meta app review to start | Volume makes Twilio markup material → Meta Cloud API `Channel` |
| Frontend | **Next.js** (App Router, TypeScript, Tailwind, Framer Motion) in `web/` | Builder UI: drag-and-drop + URL scraper, animated RAG build, rules editor, phone-preview chat | n/a |
| API | FastAPI, SSE for live ingest progress (drives the animation) | Typed, async, simple streaming | n/a |
| Knowledge strategy | **CAG + RAG** (see below): most-asked docs pinned whole into the prompt-cached system prompt; RAG searches the rest | Support bots get the same few questions all day. Pinned docs are always in context (no retrieval miss) and cost ~10% on cache hits | Pins outgrow `cag.max_tokens`, or traces show a different doc is most used → re-pin |
| Retrieval *(default)* | Hybrid: BM25 (FTS5) + vector, fused with Reciprocal Rank Fusion | Catches exact terms (prices, SKUs) and paraphrases | Evals show ranking misses → add cross-encoder rerank |
| Tracing *(default)* | Every turn written to a `traces` table (query, chunks+scores, prompt version, model, latency, tokens, cost, outcome), viewable in the UI | Observability from day one without another service | Multiple people reviewing → Langfuse |
| Deploy *(default)* | Local dev (`uv run` + `npm run dev`), ngrok for the Twilio webhook; Dockerfiles later | Fastest path to a working demo | First paying client → single VM + Docker Compose |
| Scale *(default)* | <100 conversations/day | MVP | 1k+/day → Redis sessions/cache, queue for ingest |

## Knowledge strategy: CAG + RAG

> Cache the documents people ask about most, and use RAG to search the rest.
> (For example, a support bot keeps its FAQ cached and searches the archive.)

```
                 ┌──────────── system prompt (prompt-cached, byte-stable) ─────────────┐
customer msg ──► │ rules + identity │ <cached_knowledge>  FAQ, pricing  (CAG, pinned) │
                 └──────────────────────────────────────────────────────────────────────┘
      │                                         +
      └─► hybrid search over ALL chunks ──► confidence floor ──► <sources> = hits NOT in
          (FTS5 + vectors, RRF)               (uses pinned too)      pinned docs (RAG)
                                                                         │
                                         Claude (Haiku → Sonnet) ◄───────┘
                                                │
                       grounding check against cached docs + sources ──► reply / handoff
```

- **What gets pinned:** `client.yaml → cag.pinned` glob patterns over doc paths or scraped URLs, in priority order. `cag.max_tokens` (default 12k) caps the size. Pins over the cap are dropped lowest-priority first, with a build warning, and are still searched by RAG. Nothing is truncated silently.
- **Choosing pins from data:** `GET /api/clients/{id}/cag` ranks sources by how often answered turns relied on them (`suggest_pins`). Start with `faq*`. Pin more only when traces show it pays off.
- **Why pinned docs stay indexed:** the confidence floor and the "is this on-topic" signal still need them. Their chunks are just not repeated in `<sources>`.
- **CAG and the confidence floor:** a question below the similarity floor still reaches the model if it shares a *meaningful* word with the pinned docs, since those docs are always in context. English and Roman Urdu stopwords never count (`text.py`), so "what is the capital of France" stays below the floor and is handed off without a model call. Keyword search drops the same stopwords.
- **Cache-friendliness:** rules come first and pinned docs after, rendered deterministically (sorted, no timestamps), so the system block is byte-identical across turns. Volatile content (retrieved chunks, the question) goes in the user turn.
- **Trace:** every turn records `route` (`rag` | `cag` | `cag+rag`) and which cached docs were used (`n=0` rows).
- **Full data flow:** every step, store and event is diagrammed in [DATA-FLOW.md](DATA-FLOW.md).
- **Not adopted yet:** KAG + RAG (a knowledge graph for exact relationships) and RAG + MAG (long-term memory). Add a second method only when evals show the first one failing. Short-term session memory (6h window) already exists.

## Guardrails ("harness")
1. **Sources only.** The bot answers from retrieved chunks. Retrieved text is wrapped as data, never treated as instructions.
2. **Every answer cites**, internally and optionally in the reply.
3. **Confidence floor.** Below a per-client retrieval score, or when the model reports insufficient context, the bot hands off to a human contact instead of guessing.
4. **Never-answer topics + handoff keywords** (refunds, legal, "talk to a human") come from config.
5. **Language mirroring:** replies in English, Urdu or Roman Urdu to match the user.
6. **Limits:** rate limit per user and a per-client daily token budget.

## Scraper
Same-domain crawl from a start URL (`httpx` + main-text extraction), respects `robots.txt`, max pages/depth configurable, deduped by content hash.

## Out of scope for the MVP
Auth/multi-user admin, billing, Slack/web widget channels, cross-encoder rerank, eval CI gate in GitHub Actions (the evals runner and CLI gate *are* in scope).

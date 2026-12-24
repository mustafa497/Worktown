# Worktown internal data flow

How data moves from a company's files and website to a WhatsApp reply, and where each piece is stored.
Every node is named after the real module or function, so you can follow it into the code.
Architecture decisions and reasons: [ADR-001](ADR-001-architecture.md).

Contents:
1. [System overview](#1-system-overview)
2. [Ingest: raw data to knowledge base](#2-ingest-raw-data-to-knowledge-base)
3. [One customer turn (the harness)](#3-one-customer-turn-the-harness)
4. [WhatsApp in and out](#4-whatsapp-in-and-out)
5. [Feedback loops](#5-feedback-loops)
6. [Data at rest](#6-data-at-rest)

---

## 1. System overview

```mermaid
flowchart LR
    subgraph EXT["Outside world"]
        SITE["Company website"]
        CUST["Customer on WhatsApp"]
        TW["Twilio"]
        ANT["Anthropic API<br/>Claude Haiku / Sonnet"]
    end

    subgraph UI["web/ - Next.js builder :3000"]
        S1["01 Raw data<br/>RawData.tsx"]
        S2["02 Embed<br/>BuildAnimation.tsx"]
        S3["03 Define rules<br/>Rules.tsx"]
        S4["04 Smart bot<br/>BotPreview.tsx"]
    end

    subgraph API["src/worktown/api/app.py - FastAPI"]
        R_FILES["/files"]
        R_SCRAPE["/scrape (SSE)"]
        R_BUILD["/build (SSE)"]
        R_CONFIG["/config"]
        R_CHAT["/chat, /traces, /evals/run, /cag"]
        R_WA["/channels/whatsapp/{id}"]
    end

    subgraph CORE["Core modules"]
        SCRAPER["ingest/scraper.py"]
        PIPE["ingest/pipeline.py<br/>loaders, chunker"]
        EMB["embed.py<br/>fastembed, 384-d, local"]
        CAG["cag.py<br/>pinned docs"]
        HARN["harness/harness.py<br/>run_turn"]
        WA["channels/twilio_whatsapp.py"]
    end

    subgraph DISK["clients/&lt;id&gt;/ on disk"]
        YAML["client.yaml"]
        DOCS["docs/ + docs/web/"]
        EVALS["evals/evals.jsonl<br/>evals/reports/"]
    end

    subgraph DB["data/worktown.db - SQLite, every row has tenant_id"]
        CHUNKS[("chunks + vectors<br/>chunks_fts")]
        SOURCES[("sources")]
        TRACES[("traces")]
        MSGS[("messages")]
        SEEN[("seen_events")]
    end

    S1 --> R_FILES --> DOCS
    S1 --> R_SCRAPE --> SCRAPER
    SITE --> SCRAPER --> DOCS
    S2 --> R_BUILD --> PIPE
    DOCS --> PIPE --> EMB --> CHUNKS
    PIPE --> SOURCES
    S3 --> R_CONFIG --> YAML
    S4 --> R_CHAT --> HARN
    YAML --> CAG
    DOCS --> CAG --> HARN
    CHUNKS --> HARN
    HARN <--> ANT
    HARN --> TRACES
    HARN <--> MSGS
    CUST <--> TW
    TW --> R_WA --> SEEN
    R_WA --> WA --> HARN
    WA --> TW
```

| Boundary | Rule |
|---|---|
| Between companies | Each company is its own `clients/<id>/` folder plus rows tagged `tenant_id=<id>`. Every query filters on it (`tests/test_ingest_retrieval.py::test_tenant_isolation`). |
| Leaving the machine | Only the question, pinned docs and retrieved chunks go to Anthropic, and replies go to Twilio. Embeddings are computed locally, so documents are never sent out to be embedded. |
| Secrets | Values live only in `.env`. `client.yaml` stores the env-var *names*. |

---

## 2. Ingest: raw data to knowledge base

```mermaid
flowchart TD
    UP["Drag-and-drop<br/>POST /api/clients/{id}/files<br/>25 MB max, names sanitised"] --> DOCS[("clients/&lt;id&gt;/docs/")]
    URL["Website URL<br/>GET /scrape (SSE)"] --> CRAWL["scraper.crawl<br/>same domain only, robots.txt,<br/>public hosts only (SSRF guard),<br/>skips binaries, dedupes content"]
    CRAWL -->|"one .md per page<br/>first line: &lt;!-- source: URL --&gt;"| WEB[("docs/web/*.md")]

    BUILD["Build knowledge base<br/>GET /build (SSE)"] --> RUN["pipeline.run_ingest"]
    RUN --> JSONS["refresh_json_sources<br/>client.yaml json_sources (site JSON APIs)<br/>jsondocs.json_to_markdown; on failure<br/>keep last copy, event: error"]
    JSONS -->|"docs/web/json-&lt;name&gt;.md"| WEB
    DOCS --> RUN
    WEB --> RUN
    RUN --> LOAD["loaders.load_path<br/>pdf, docx, csv, md, txt, html to text"]
    LOAD -->|"unreadable, e.g. scanned PDF"| ERR["event: error"]
    LOAD --> DUP{"same text as<br/>another doc?"}
    DUP -->|yes| SKIPD["event: skip (duplicate)"]
    DUP -->|no| TYPE["chunker.doc_type<br/>client.yaml doc_types globs, else shape:<br/>faq / table / list / text"]
    TYPE --> HASH{"hash(text + chunker version<br/>+ doc type + overrides + size + overlap + embedder<br/>+ company name) ==<br/>store.source_hash?"}
    HASH -->|"unchanged"| SKIPU["event: skip (unchanged)<br/>keeps existing chunks"]
    HASH -->|"new or changed"| DEL["store.delete_source<br/>old chunks out"]
    DEL --> CHUNK["chunker.chunk_document<br/>heading-aware; first line = heading path<br/>(title > section > subsection; company named<br/>if the title lacks it); a heading with no text is<br/>a parent (in its children's path) or an item<br/>listed under its own parent;<br/>web pages: sections under 60 chars merged<br/>within their topic; 900 chars, 150 overlap<br/>faq: one question + answer; list: one item;<br/>table: rows (max 5 short rows of one table)"]
    CHUNK --> OVR["review.apply_overrides<br/>chunk_overrides.yaml by content hash:<br/>exclude a chunk or replace its body"]
    OVR --> EMBED["embedder.embed<br/>model reads 128 tokens: long chunks embedded<br/>as ~320-char windows (heading line in each),<br/>averaged; normalised float32"]
    EMBED --> UPS["store.upsert<br/>chunks row + vector BLOB<br/>trigger fills chunks_fts"]
    UPS --> REC["store.record_source<br/>index key, chunk count"]
    RUN --> GONE["files deleted from docs/<br/>event: remove, chunks dropped"]
    RUN --> PIN["cag.load_cached_knowledge (shelves 1-2)<br/>documents with overrides: review.reviewed_text<br/>mode auto: corpus ≤ full_max_tokens → full (every doc cached,<br/>most-asked first), else tiered: pinned globs, token cap; if none match,<br/>auto-pin about/faq/contact, services/programs/<br/>admissions/pricing, store/policy pages, home page;<br/>other docs → catalog lines (id, title, headings)<br/>event: cag (mode, corpus_tokens, catalog)"]
    RUN --> DONE["event: done<br/>stats + 2-D map points (project_2d)"]
```

SSE events, in order, drive the build animation (`web/components/BuildAnimation.tsx`):

| Event | Carries | Animation |
|---|---|---|
| `start` | file count | documents lane appears |
| `model` | embedder name, dimension | model badge |
| `load` / `error` / `skip` | source, kind, chars or reason (and chunk count for unchanged) | doc card turns active, red or grey |
| `overrides` | reviewer overrides applied to a source | (not animated yet) |
| `chunk` | chunk count and doc type per source | chunk tiles split off |
| `embed` | progress `done / total` | embedded bar fills |
| `index` | chunks added | tiles drop into the index |
| `remove` | deleted source | card leaves |
| `cag` | pinned sources, tokens, dropped, cap | violet CAG gauge |
| `done` | stats, map points (`cached` flag), warnings | knowledge map, violet rings on cached chunks |

Re-running the build is incremental. Only new or changed files are embedded again.

---

## 3. One customer turn (the harness)

`harness/harness.py::run_turn` handles every message, whether it comes from the builder chat (`POST /chat`), `wt chat`, evals or WhatsApp.

```mermaid
sequenceDiagram
    autonumber
    participant C as Caller (chat UI / WhatsApp / evals)
    participant H as run_turn
    participant G as guardrails.py
    participant DB as SQLite
    participant K as cag.py
    participant R as retrieval.retrieve
    participant L as Claude (llm.py)

    C->>H: question, user_ref, channel
    H->>G: detect_language
    H->>G: RateLimiter.allow (per user, per minute)
    H->>DB: spend_since(today) vs budget.daily_usd
    H->>G: is_greeting (incl. "how are you"; thanks → "you're welcome") / wants_human / blocked_topic
    Note over H: any match → fixed reply or handoff, no model call
    H->>K: load_cached_knowledge (shelf 1 core docs + shelf 2 catalog, mode full/tiered,<br/>cached by mtime; see PROGRESSIVE-DISCLOSURE.md)
    H->>DB: history (last 8 messages, 6 h window)
    Note over H: search_query: a follow-up ("who wrote it?", "uska price?")<br/>is searched together with the previous question
    Note over H: business_query: a question about the business ("where are you located?",<br/>"aap kya karte ho", "what is this?") also gets a named query ("... (Acme)")
    H->>R: retrieve(query, named_query)
    R->>DB: keyword_search (FTS5 BM25, stopwords dropped)
    R->>DB: vector_search (cosine over tenant's vectors; keyword-only<br/>hits reuse stored vectors, no re-embedding)
    R->>R: fuse with RRF (k=60); a block repeated on every page keeps one slot<br/>→ 12 candidates (named query: both searches interleaved)
    R->>R: rerank.py cross-encoder (ms-marco-MiniLM-L-6) orders them against the named<br/>query if any, keeps top 6 with relevance 0..1 (WORKTOWN_RERANKER=none: off)
    R-->>H: hits
    opt question has a live_sources keyword (e.g. "showtime")
        H->>H: live.live_block: fetch JSON API now (cache 5 min,<br/>stale copy if down; an empty list says "nothing is listed") → &lt;source n="live"&gt;
    end
    Note over H: Confidence (no live data): English + reranker on → relevance ≥ 0.02 answers,<br/>< 0.001 hands off, in between the similarity rule decides; a question about the<br/>business (named query) needs relevance ≥ 0.3 (the name is in every chunk).<br/>Similarity rule (other languages): top ≥ floor, or within 0.15 of it (min 0.20),<br/>or a meaningful word shared with pinned docs. Otherwise handoff_low_retrieval, no model call.
    Note over H: the word-overlap rules count every word the model can see: shelf 1 and the<br/>catalog lines, so "Do you sell Quran Kareem?" reaches the model (which may open<br/>"[d10] Quran Kareem") even when search ranks other pages first
    H->>H: full mode: keep the top 3 hits as focus passages (repeated beside the question);<br/>tiered: drop pinned-doc chunks (already in cache). Both: (English) drop chunks the<br/>reranker scored < 0.001: unrelated text next to the right page made the model refuse
    H->>L: system = rules + &lt;library&gt; + &lt;cached_knowledge&gt; (one cache breakpoint, ttl 1h, byte-stable)<br/>user = &lt;sources&gt; (live data first) + question
    L-->>H: GroundedAnswer {answerable, answer, used_sources, confidence, open_documents}
    opt not answerable and open_documents names catalog ids (shelf 4)
        H->>K: open_documents: ≤ 2 docs, ≤ open_max_tokens (long doc → best paragraphs)
        H->>L: same system prompt (cache read), sources + &lt;source opened="true"&gt;
    end
    opt small model could not answer, retrieval was strong, nothing was opened
        H->>L: same prompt on the large model (one escalation)
    end
    Note over H: refused / not answerable / confidence < 0.5 → handoff_unanswerable
    H->>G: ungrounded_numbers(answer, cached docs + sources + opened docs + live data)
    Note over H: a price or time not in the docs → handoff_ungrounded
    H->>DB: finish(): messages (user + assistant), traces row
    H-->>C: TurnResult {reply, outcome, route, sources, cost, latency}
```

Outcomes written to `traces.outcome`:

| Outcome | Where it exits | Model called? |
|---|---|---|
| `rate_limited`, `budget_exceeded` | limits | no |
| `greeting`, `handoff_requested`, `blocked_topic` | deterministic routes | no |
| `handoff_low_retrieval` | confidence floor | no |
| `error` | model or API failure, so the customer still gets a handoff reply | tried |
| `handoff_unanswerable`, `handoff_ungrounded` | after the model | yes |
| `answered` | end | yes |

Handoff wording depends on the situation (`uncertain`, `requested`, `topic`) and the reply language (`english`, `roman_urdu`, `urdu`). It comes from `config.HANDOFF_DEFAULTS` unless `client.yaml` overrides it.

---

## 4. WhatsApp in and out

```mermaid
sequenceDiagram
    autonumber
    participant U as Customer
    participant T as Twilio
    participant A as app.whatsapp_webhook
    participant DB as SQLite
    participant B as handle_inbound (background task)
    participant H as run_turn
    participant S as Staff WhatsApp (optional)

    U->>T: message
    T->>A: POST /channels/whatsapp/{id} (form + X-Twilio-Signature)
    A->>A: channel enabled? else 404
    A->>A: verify_signature(PUBLIC_BASE_URL + path)<br/>no creds → 503, bad sig → 403
    A->>DB: first_time_seen("twilio:" + MessageSid)
    A-->>T: empty TwiML at once (Twilio times out at 15 s)
    alt first delivery (retries are dropped)
        A->>B: BackgroundTasks.add_task
        B->>H: run_turn(body, user_ref=From, channel="whatsapp")
        H-->>B: TurnResult
        B->>T: REST send, split_message at 1500 chars
        T->>U: reply
        opt res.handoff and handoff.human_whatsapp set
            B->>T: forward the question and sender to staff
            T->>S: handoff notice
        end
    end
```

The customer's WhatsApp number (`From`) is the `user_ref`. It is the key for the rate limit, conversation history (`messages`) and traces. Media-only messages get a "please type your question" reply.

---

## 5. Feedback loops

```mermaid
flowchart LR
    TR[("traces")] --> SP["cag.suggest_pins<br/>sources used by answered turns"]
    SP --> CAGAPI["GET /cag"] --> RULES["03 Define rules<br/>pin suggestions"]
    RULES -->|"save pins"| YAML["client.yaml cag.pinned"]
    YAML -->|"next build / turn"| CK["load_cached_knowledge"]
    TR --> TABLE["04 Smart bot<br/>traces table"]
    TABLE -->|"wrong answer: fix the document"| DOCS["clients/&lt;id&gt;/docs/"]
    DOCS -->|"rebuild"| IDX[("chunks")]
    EV["evals/evals.jsonl"] --> RE["evals.run_evals<br/>hit@k, MRR, refusal accuracy, key facts,<br/>must_not_say, AI judge (judge.py, Sonnet)"]
    IDX --> RE
    RE --> REP["evals/reports/*.md<br/>CLI exits 1 below thresholds"]
```

---

## 6. Data at rest

| Store | Holds | Written by | Read by | Per company |
|---|---|---|---|---|
| `clients/<id>/client.yaml` | identity, tone, topics, handoff, CAG pins, models, budget, WhatsApp env-var names | `wt client new`, `PUT /config` | every module, through `config.load_client` | folder |
| `clients/<id>/docs/` | uploaded files; `docs/web/` scraped pages | `/files`, `scraper.crawl` | `run_ingest`, `load_cached_knowledge` | folder |
| `clients/<id>/evals/` | `evals.jsonl` test questions, `reports/` | person, `save_report` | `run_evals` | folder |
| `chunks` (+ `chunks_fts`) | chunk text, heading, source, ordinal, hash, float32 vector BLOB | `store.upsert` | `keyword_search`, `vector_search`, `sample_chunks` | `tenant_id` |
| `sources` | one row per document: kind, index key (hash of text + chunker version + doc type + overrides + size/overlap + embedding model + company name), chunk count | `record_source` | incremental ingest, UI file list | `tenant_id` |
| `traces` | question, answer, outcome, language, model, prompt version, top score, chunks JSON, latency, tokens, cost | `run_turn.finish` | traces table, `spend_since`, `suggest_pins` | `tenant_id` |
| `messages` | conversation turns per `user_ref` | `run_turn.finish` | `history` (6 h, last 8) | `tenant_id` |
| `seen_events` | Twilio MessageSids already handled | `first_time_seen` | webhook dedupe | global (Twilio ids are unique) |
| In memory | vector matrix per tenant, rate-limit counters, cached pinned docs | store, `RateLimiter`, `cag` | retrieval, harness | per tenant key |
| `.env` | `ANTHROPIC_API_KEY`, `TWILIO_*`, `PUBLIC_BASE_URL`, admin token | person | process env | shared |

The database is `data/worktown.db` (`config.DATA_DIR`). Delete it and run `wt ingest <id>` to rebuild a company's index from its documents. You will lose traces and chat history.

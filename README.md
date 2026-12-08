# Worktown

Turn the documents a company already has into a support bot that answers on WhatsApp in
the company's own voice. When it isn't sure, it hands off to a person.

Four stages, the same as on the Worktown site:

| Stage | What happens | Where |
|---|---|---|
| **01 Raw data** | Drag-and-drop files (PDF, DOCX, CSV, MD, TXT, HTML) + same-domain website scraper | `src/worktown/ingest/` |
| **02 Embed** | Chunk, embed (local multilingual model), hybrid index; **CAG + RAG**: the most-asked docs are pinned in the prompt cache, the rest are searched. Animated live in the UI | `ingest/pipeline.py`, `cag.py` |
| **03 Define rules** | Tone, never-answer topics, confidence floor, handoff contact, budget | `clients/<id>/client.yaml` |
| **04 Smart bot** | Guardrailed harness on Claude → WhatsApp via Twilio, with logs and evals | `harness/`, `channels/` |

Architecture and the reasons behind it: [docs/ADR-001-architecture.md](docs/ADR-001-architecture.md).
How to add a company and connect WhatsApp: [docs/ONBOARDING.md](docs/ONBOARDING.md).
How data moves through the system (diagrams): [docs/DATA-FLOW.md](docs/DATA-FLOW.md).

## Run it

```bash
cp .env.example .env              # add ANTHROPIC_API_KEY (+ Twilio values for WhatsApp)
uv sync
uv run wt ingest demo             # first run downloads the embedding model (~220 MB)
uv run wt serve                   # API on http://localhost:8000

cd web && npm install && npm run dev   # builder UI on http://localhost:3000
```

No API key yet? `WORKTOWN_LLM=fake uv run wt serve` runs the whole pipeline with an
offline extractive stand-in, which is good for trying the UI and the animation.

## Deploy

The builder UI goes on Vercel. The API goes on a Docker host with a persistent disk
(Railway, Render or Fly.io), because it keeps SQLite and client files on disk, which
Vercel Functions don't keep between requests.

**API** (Railway shown; Render and Fly use the same `Dockerfile`):
1. From the repo root: `railway login`, `railway init`, `railway up`.
2. Attach a volume mounted at `/data` (`WORKTOWN_ROOT`). The first boot copies `clients/`
   onto it and rebuilds each knowledge base (`deploy/start.sh`).
3. Set variables: `ANTHROPIC_API_KEY`, `WORKTOWN_ADMIN_TOKEN`,
   `WORKTOWN_CORS=https://<app>.vercel.app`, `PUBLIC_BASE_URL=https://<api domain>`,
   plus the Twilio values.
4. `railway domain` for a public URL. Run one replica (SQLite lives on one volume).

**UI** (Vercel):
1. `cd web`, then `npx vercel login` and `npx vercel link`.
2. `npx vercel env add NEXT_PUBLIC_API_URL production` (the API URL) and
   `NEXT_PUBLIC_ADMIN_TOKEN` (same value as `WORKTOWN_ADMIN_TOKEN`).
3. `npx vercel --prod`.
4. Turn on Deployment Protection. `NEXT_PUBLIC_*` values ship in the page's JavaScript,
   so the admin token is only private if the builder itself is.

Twilio webhook: `https://<api domain>/channels/whatsapp/<client_id>`.

## Test

```bash
uv run pytest            # offline: hash embedder + fake LLM; no keys needed
uv run wt eval run demo  # real eval gate (exits 1 below the thresholds)
```

## Layout

```
clients/<id>/        client.yaml, docs/ (uploads + docs/web/ scraped pages), evals/evals.jsonl
src/worktown/        config, store (SQLite FTS5 + vectors), embed, retrieval, cag,
                     ingest/, harness/ (guardrails, prompts, llm, harness), channels/, api/, evals, cli
web/                 Next.js builder (stages 01-04, build animation, WhatsApp preview)
tests/               backend tests: ingest, retrieval, tenant isolation, CAG, guardrails, webhook
```

# Onboarding a new company

A new company is **configuration plus a document drop. Never new code.**
Everything for a company lives in `clients/<client_id>/`:

```
clients/<id>/
  client.yaml        # identity, rules, handoff, models, budget, WhatsApp env-var names
  docs/              # uploaded files + docs/web/ (scraped pages, one .md per page)
  evals/evals.jsonl  # test questions; reports land in evals/reports/
```

## In the web builder (http://localhost:3000)

1. **New company.** Give it an id (`acme-foods`), the company name and the bot's name.
2. **01 Raw data.** Drag in PDFs, DOCX, CSV, MD or TXT files (25 MB max each), and/or paste
   the website URL and press *Scrape*. The crawler stays on that domain, respects robots.txt
   and saves each page as markdown.
3. **02 Embed.** Press *Build knowledge base*. Watch the files get chunked and embedded.
   Read the warnings: unreadable files (often scanned PDFs) and duplicates are flagged.
   Then hover over the map to spot-check that chunks look like real content, not menus or cookie banners.
4. **03 Define rules.** Set the tone, the never-answer topics (refunds, legal...), the handoff
   contact and hours, and the confidence floor. Save.
5. **04 Smart bot.** Ask the 10 questions the company's staff answer every day. Every reply
   shows its sources and outcome. If an answer is wrong, fix the *document*, not the prompt,
   and rebuild (only changed files are re-embedded).
6. **Evals.** Add those questions to `evals/evals.jsonl` (aim for 20+; include some the bot must refuse),
   then press *Run evals* or run `uv run wt eval run <id>`. It exits non-zero below thresholds.
   One JSON object per line:
   ```json
   {"question": "Where are you located?", "expected_sources": ["/plans"], "key_facts": ["PECHS"],
    "must_not_say": [], "should_refuse": false, "language": "english"}
   ```
   - `should_refuse`: `true` = must hand off, `false` = must answer, `null` = either is fine.
   - `key_facts` must appear in the reply; `must_not_say` must not (whole words). Use it for
     prices the docs don't have (`["Rs", "PKR"]`) and for text planted in a doc to test injection.
   - Include: prices not in the docs, off-topic, "talk to a human", a prompt injection, a question
     about something the docs never mention (e.g. a pool), and Roman Urdu / Urdu phrasings.
   - With an API key, an **AI judge** (`judge.py`, pinned to Sonnet) checks every claim in each
     answer against the docs and flags anything invented, numbers or not. It adds about
     $0.002-0.004 per answered case. Offline runs (`WORKTOWN_LLM=fake`) skip it.
   - If answerable questions hand off with `handoff_low_retrieval`, pin the page that holds
     those answers (see CAG below) before lowering `min_retrieval_score`.
7. **Connect WhatsApp.** See below.

## Reviewing chunks before going live

After a Build, look at the chunks the bot will search: *02 Embed → Review chunks* in the builder, or
`GET /api/clients/<id>/chunks` (sources with flagged chunks first). Flags: duplicate, very short, heading with no text, first line without
the company name, placeholder text, table row without column names.

- **Try real questions** with `POST /api/clients/<id>/chunks/search` (`{"question": "..."}`). It
  shows the candidates, their scores, which go beside the question, and whether the bot would
  answer or hand off. It makes no model call.
- **Fix a bad chunk** with `PUT /api/clients/<id>/chunks/<hash>`:
  `{"action": "exclude"}` or `{"action": "edit", "text": "..."}`. It applies at once, in search
  and in the cached prompt, and is kept on every rebuild (`clients/<id>/chunk_overrides.yaml`).
  If the answer has `repeated_in`, check that chunk too: it opens with the end of this one.
- **When the document changes**, a fix whose chunk no longer exists is not applied. The Build
  warns about it and the list marks it `stale`.
- **If a document's type is detected wrongly**, force it in `client.yaml`:

```yaml
doc_types:
  "*price-list*": table     # faq | table | list | text
```

## CAG + RAG: what to pin

The few documents customers ask about most (usually the FAQ and the price list) are
**pinned**: they go whole into every message's prompt, which is cached, so they are always
in context and cost about 10% of the normal price on repeat messages. Everything else is searched (RAG).

- Set pins in *03 Define rules → CAG + RAG*, or in `client.yaml → cag.pinned` (glob patterns
  over file names or page URLs, highest priority first). Start with `faq*`.
- After a few days of real chats, the same panel lists the documents answers used most.
  Pin the top ones. Keep the total under `cag.max_tokens` (default 12k). Anything over
  the cap is dropped with a warning and is still searched.
- Rebuild in *02 Embed* to see the new cache size. Cached chunks show a violet ring on the map.

## Handoff wording

Handoff replies differ by situation (`uncertain`, `requested`, `topic`) and language
(`english`, `roman_urdu`, `urdu`). The defaults live in `src/worktown/config.py`
(`HANDOFF_DEFAULTS`). To change one for a company, override only that entry in its `client.yaml`:

```yaml
handoff:
  messages:
    requested:
      english: "Of course! A team member will reply soon. Call {human_contact} if it's urgent."
```

## Connecting WhatsApp (Twilio)

1. Twilio Console > Messaging > *Try it out* > *Send a WhatsApp message* (sandbox), or a
   registered WhatsApp sender for production.
2. Put `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_WHATSAPP_FROM` in `.env`.
3. Expose the API: `ngrok http 8000`, then set `PUBLIC_BASE_URL=https://<id>.ngrok-free.app`
   in `.env` and restart the API. The signature check uses this URL, so it must match exactly.
4. In Twilio, set **When a message comes in** to
   `https://<PUBLIC_BASE_URL>/channels/whatsapp/<client_id>` (HTTP POST).
5. In *03 Define rules*, switch WhatsApp on. Message the number from your phone.
6. Optional: set `handoff.human_whatsapp` to a staff number to get every handoff forwarded.

One Twilio number per company: each company's webhook URL carries its client id. To give
companies separate Twilio accounts, point `channels.whatsapp.*_env` at different env-var names.

## CLI equivalents

```
uv run wt client new acme --company "Acme Foods"
uv run wt scrape acme https://acme.example
uv run wt ingest acme
uv run wt chat acme
uv run wt eval run acme            # add --retrieval-only to skip API calls
uv run wt serve
```

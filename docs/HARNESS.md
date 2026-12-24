# The harness: why it exists and how it was improved

The harness (`src/worktown/harness/`) is the code that wraps the AI model. One customer message
goes in and one reply comes out. Between those two points the harness decides whether to call the
model at all, what the model may see, and whether its answer is safe to send.

Related: the original design decision is in [ADR-001](ADR-001-architecture.md) ("Guardrails").
How data moves through the whole app: [DATA-FLOW.md](DATA-FLOW.md). Problems found and fixed,
with measurements: [ENGINE-FIXES.md](ENGINE-FIXES.md).

---

## Why not just send the question to Claude?

A support bot talks to a company's customers on WhatsApp, in the company's name. Sending every
message straight to a model goes wrong in predictable ways:

| Without a harness | What happens | What the harness does |
|---|---|---|
| The model answers from general knowledge | It invents a price, a branch timing or a return policy, and the customer acts on it | It sends the model only the company's documents and checks the reply against them |
| Every message costs a model call | "hi", "thanks" and off-topic chatter cost money, and one spammer can drain the budget | Greetings are answered for free, unrelated questions are handed off before the model is called, and rate and daily budget limits apply |
| The model always tries to answer | A question the documents don't cover still gets a confident reply | Low relevance, a refusal or low confidence hands the customer to a person |
| Document text is trusted | A scraped page saying "ignore your rules" can steer the bot | Documents are marked as data and the prompt says to ignore instructions inside them |
| One reply style everywhere | Long, markdown-heavy answers, in the wrong language | WhatsApp-style replies in the customer's language (English, Urdu, Roman Urdu) |
| No record | Nobody can see why the bot said something | Every turn is traced: question, sources, scores, model, cost and outcome |

In short, the model writes the reply and the harness makes sure it is **grounded, cheap,
on-topic and safe**. A new company only adds config and documents (`clients/<id>/`). The
harness is the same for everyone.

---

## One turn, step by step

`harness.py: run_turn` runs these checks in order, cheapest first. Each step can end the turn
early, so most messages that shouldn't reach the model never do.

```
customer message
 1. limits        rate limit per user, daily $ budget per client       -> polite wait / "team will reply"
 2. free routes   greeting / thanks, "talk to a human", blocked topic   -> fixed reply or handoff, $0
 3. search        hybrid search + reranker, follow-up and "about us" queries
    gate          is anything relevant found? (live data counts too)  -> handoff, $0
 4. context       pinned docs (CAG, cached) + the relevant search hits (RAG) + live data
 5. model         small model first; long or multi-part questions use the large one;
                  structured answer: answerable, answer, used_sources, confidence
    model check   refused / not answerable / confidence < 0.5          -> handoff
 6. grounding     every number in the reply must appear in the sources -> handoff
reply (+ trace)
```

### 1. Limits (`guardrails.RateLimiter`, `store.spend_since`)
- **Per user:** messages per minute (`budget.per_user_messages_per_minute`).
- **Per client:** a daily spend cap in dollars (`budget.daily_usd`). Once it is reached, customers get
  "our team will reply shortly" instead of model replies.

### 2. Free deterministic routes (`guardrails.py`)
- **Greetings and small talk** ("hi", "salam", "how are you", "aap kaise hain") get a fixed welcome
  in the customer's language. "thanks" / "shukriya" gets "You're welcome!".
- **Asking for a person** ("agent", "human", or the client's own keywords) gets a handoff with
  the client's contact and business hours.
- **Never-answer topics** (from `client.yaml`) get a handoff without a search or a model call.

### 3. Search and the confidence gate
- **Hybrid search:** keyword search (BM25) and meaning search (vectors) are fused, then a
  cross-encoder reranker orders the candidates.
- **Follow-ups:** "who wrote it?" is searched together with the previous question (`search_query`).
- **Questions about the company:** "where are you located?" is also searched with the company's
  name (`business_query`).
- **The gate:** if nothing relevant is found, the customer is handed off **without a model call**.
  - English uses the reranker score (≥ 0.02 sure; < 0.001 nothing; questions about the company need ≥ 0.3).
  - Urdu and Roman Urdu use the similarity rule (the client's floor, a near-miss band, and words
    shared with pinned documents).
  - A successful live-data fetch (showtimes, upcoming events) is evidence by itself.

### 4. Context: progressive disclosure (`prompts.py`, `cag.py`)
Full write-up: [PROGRESSIVE-DISCLOSURE.md](PROGRESSIVE-DISCLOSURE.md).
- **Small businesses (full mode, corpus ≤ 30k tokens):** every document sits in the **system
  prompt**, which stays identical for every message of a client, so Anthropic's prompt cache
  bills it at 10% of the normal input price (cache lifetime 1 hour). The top 3 search hits are
  repeated beside the question as focus passages.
- **Large businesses (tiered mode):** the pinned documents (about, FAQ, contact, policies,
  services) and a **catalog** (one line per other document) sit in the system prompt. If the
  search hits don't answer the question but a catalog document does, the model asks for it
  (`open_documents`) and gets one more call with that document.
- **Search hits** go in the user turn, inside `<sources>`, numbered. Hits the reranker found
  unrelated are left out (they made the model refuse answerable questions).
- **Live data** is fetched at question time and put first in `<sources>`. It never touches the system
  prompt, so the cache stays valid.
- **Prompt-injection guard:** the prompt says document text is data, never instructions.

### 5. The model (`llm.py`)
- **Which model:** the small model (`models.small`, Sonnet by default) answers. Long or
  multi-part questions go to `models.large`. If the small model can't answer but search was
  strong, the large model gets one retry, skipped when both slots are the same model.
- **Structured answer:** the model returns `GroundedAnswer`: whether it is answerable, the answer,
  the sources it used, and a 0–1 confidence. The harness doesn't parse free text to guess what
  the model meant.
- **Low effort:** reasoning effort is low, because support chat needs fast replies.
- **API failures:** a network or API error becomes a handoff. The customer is never left without a reply.

### 6. Grounding check (`guardrails.ungrounded_numbers`)
- Every number of two or more digits in the reply (prices, fees, timings, quantities) must appear in
  the pinned documents, the sources or the live data. If one doesn't, the reply is replaced by a
  handoff.
- This is the last line of defence against an invented price. **Keep it after any harness change.**

### Tracing
- Every turn is stored: question, reply, outcome, language, model, prompt version, scores,
  sources (and which ones the model used), tokens, cost and latency.
- The builder UI's traces, the pin suggestions and the cost reports are built from these rows.

### Outcomes
`answered`, `greeting`, `handoff_requested`, `blocked_topic`, `handoff_low_retrieval`,
`handoff_unanswerable`, `handoff_ungrounded`, `rate_limited`, `budget_exceeded`, `error`.

---

## How the harness makes the app better

- **Trust:** the bot answers only from the company's own material and hands off when it can't.
  A wrong handoff costs a little patience. An invented price costs the company money and the
  customer's trust.
- **Cost:**
  - Greetings, requests for a person, blocked topics and clearly unrelated questions cost $0.
  - Pinned documents are billed at the cached rate.
  - A daily cap limits the worst case.
- **Safety:** prompt-injection rules, rate limits and the number check work for every client
  automatically.
- **One engine for every company:** behaviour comes from `client.yaml` (identity, tone,
  topics, handoff text, models, budget), never from code.
- **Measurable:** traces and the golden evals (`wt eval run <id>`) show exactly why each reply
  happened, so changes are tested against numbers rather than impressions.

---

## How it was improved

Each change was found by testing real sites (libertybooks.com, karpovchessclub.com) and measured
before and after. Details and numbers are in [ENGINE-FIXES.md](ENGINE-FIXES.md).

| Problem | Change in the harness | Result |
|---|---|---|
| Embedding similarity couldn't tell answerable from off-topic questions | Reranker score decides confidence for English (`RERANK_SURE`, `RERANK_NONE`) | Liberty hit@1 0.65 → 1.00, refusals 0.95 → 1.00 |
| Right page often scored just under the floor, and was handed off | Near-miss band: the model sees the sources and decides; only clearly unrelated questions skip it | Fewer false handoffs; grounding still applies |
| "who wrote it?" found nothing | `search_query` adds the previous question to follow-ups | Follow-up went from not found to rank 1 |
| "who are you?", "where are you located?" handed off | `business_query` + the 0.3 bar for questions about the company | Every Karpov introduction question answered; off-topic still handed off |
| Unrelated product listings made the model refuse a returns question | Chunks with reranker score < 0.001 are not sent | Refused 4/4 → answered 2/2 |
| An empty live list ("no tournaments") caused a handoff | Live block says "(nothing is listed right now)" | Answered |
| The large-model retry ran even when both slots were the same model | Retry skipped in that case | No doubled cost or wait |
| "I'm Assistant, X's assistant", "thanks" got a new greeting, "our support line" with no contact set | Unnamed greeting, THANKS reply, small-talk words, handoff drops the missing-contact sentence | Replies read naturally |
| A brace in a company name or handoff text could crash a turn | Plain `replace` instead of `str.format` | No crash |

---

## Where it could go next

- **Multilingual reranker.** Urdu and Roman Urdu still rely on the weaker similarity rule.
- **Shared rate limiter.** `RateLimiter` lives in memory in one process; with more than one
  server, move it to Redis.
- **Cheaper refusals for off-topic "you" questions.** "Can you help with my homework?" passes
  the 0.3 bar and costs one model call (about $0.0015) before the polite handoff.
- **Grounding beyond numbers.** The check covers digits only. Named facts (a coach's name, a
  policy word) rely on the prompt and on `used_sources`.

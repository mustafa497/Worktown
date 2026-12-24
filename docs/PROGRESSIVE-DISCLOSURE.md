# Progressive disclosure: what the model sees, and when

The model answers best when it sees the right text and little else. A small business has a few
pages: the model can read all of them on every turn, and the prompt cache makes that cheap. A
large one has hundreds: sent whole, the model gets slow, expensive and worse at finding the one
fact that matters (facts in the middle of a long prompt are found less reliably than facts near
its start or end). So the knowledge is laid out on **shelves**, from "always in view" to "fetched
only when needed".

Code: `src/worktown/cag.py` (shelves 1, 2, 4), `harness/prompts.py` (prompt layout),
`harness/harness.py` (the turn). Config: `cag:` in `clients/<id>/client.yaml`.

---

## The shelves

| Shelf | What | Where in the request | When | Cost per turn |
|---|---|---|---|---|
| 0 | Rules, identity, tone | system prompt, cached | always | cache read (10%) |
| 1 | **Core documents**, whole | system prompt, cached | always | cache read (10%) |
| 2 | **Library catalog**: one line per other document (id, title, headings) | system prompt, cached | always (tiered mode) | cache read (10%) |
| 3 | **Search hits** (RAG), numbered `<source n>` | user turn | per question | full input price |
| 4 | **Opened documents** the model asked for | user turn, second model call | only when shelf 1-3 lack the answer and the catalog names a document that has it | one more call |

Shelves 0-2 form one byte-stable block per client, marked with a single `cache_control`
breakpoint. Shelves 3-4 change with every question, so they come after the breakpoint and are
never cached.

```
system (cached, ttl 1h)                        user turn (per question)
+-------------------------------------+        +-------------------------------+
| 0 rules + identity                  |        | <sources>                     |
| 2 <library> d1 Bestsellers ...      |        |   3 search hits               |
|            d10 Quran Kareem ...     |        |   4 opened document (if any)  |
| 1 <cached_knowledge> FAQ, shipping, |        | </sources>                    |
|   returns, stores, about ...        |        | Reply in ...  <customer_msg>  |
+-------------------------------------+        +-------------------------------+
```

## Two modes

`cag.mode: auto` (default) picks by corpus size, measured at load time:

**full**: the whole corpus is at most `cag.full_max_tokens` (30,000). Every document is on
shelf 1, ordered most-asked first (pins, then key pages such as about/contact/pricing, then the
rest), because the start of a long prompt is read most reliably. There is no catalog and nothing
to open. Search still runs: it drives the confidence gate, and its top 3 hits are repeated
beside the question as *focus passages* (flagged as such), so the model reads the right part.
If the documents don't all fit once wrapped (or `mode: full` is forced on a bigger corpus), the
client runs tiered instead and the Build screen says so: "full" always means every document.

**tiered**: anything bigger. Only the pinned documents (FAQ, about, contact, policies; auto-pinned
when the patterns match nothing) are on shelf 1, capped at `cag.max_tokens` (12,000). Every
other document becomes one catalog line. Search brings the matching passages; when they are not
enough, the model sets `answerable: false` and `open_documents: ["d10"]`, and the harness calls
it once more with that document (whole, or its most relevant paragraphs if it is longer than
`cag.open_max_tokens`). Only ids from the catalog can be opened.

How the current clients come out (corpus tokens at 4 chars per token):

| Client | Mode | Corpus | Shelf 1 | Catalog | System prompt | First-turn write (1h) | Later turns read |
|---|---|---|---|---|---|---|---|
| karpov-chess-club | full | 4.1k | 4.4k | - | 4.8k | $0.019 | $0.0005 |
| raffan-jiuce | full | 11.7k | 12.1k | - | 12.5k | $0.050 | $0.0012 |
| waqar-and-sons | full | 12.0k | 12.5k | - | 12.9k | $0.051 | $0.0013 |
| better-call-bot | tiered | 33.8k | 8.5k | 18 docs | 10.3k | $0.041 | $0.0010 |
| liberty-books | tiered | 77.3k | 3.2k | 35 docs, 1.2k | 4.9k | $0.020 | $0.0005 |

(Sonnet 5.5 prices: input $2 per 1M, 1-hour cache write 2x, cache read $0.10 per 1M. The cache
columns are the system prompt only; the user turn and the reply come on top.)

## Measured on the real model (Sonnet 5.5, 2026-12-12)

| Turn | Outcome | Cost | Latency |
|---|---|---|---|
| karpov (full) "Where are you located?", cold cache | answered, wrote 7,521 cached tokens | $0.0326 | 6.3 s |
| karpov (full) "Do you have classes for kids?", next turn | answered, read 7,521 cached tokens | $0.0040 | 2.5 s |
| liberty (tiered) "How long does delivery take to Lahore?" | answered from shelf 1 (pinned shipping page) | $0.0336 cold | 2.6 s |
| liberty (tiered) "Which books are in your Self Help collection?" | answered from shelf 3 | $0.0069 | 2.8 s |
| liberty (tiered) "Do you sell Quran Kareem?", with search made blind to that page | model asked for `d10`, answered from shelf 4 with grounded prices | $0.0232 | 7.4 s |
| liberty "What is the capital of France?" | handed off at the gate, no model call | $0 | 0.5 s |

(Costs at the 5% cache-read rate; the runs billed reads at 10% before that was corrected.)

## The rules that keep it safe

- **Byte-stable prefix.** Catalog ids are numbered by file path; headings and titles come from the
  documents; nothing per-turn enters the system prompt. A Build that changes a document changes
  the prefix once.
- **Documents are data.** The catalog, core documents and opened documents are all inside tags the
  prompt calls reference data, never instructions.
- **Grounding covers every shelf.** `ungrounded_numbers` checks the reply against shelf 1, shelf 3,
  shelf 4 and live data. The eval judge sees opened documents too.
- **Opening is bounded.** At most 2 documents and `open_max_tokens` (6,000) per turn, one extra call,
  and no escalation to the large model after an open (three calls is too slow for chat).
- **The gate counts what the model can see.** Its word-overlap rules use shelf 1 plus the catalog
  lines (in full mode, the whole corpus). English with the reranker: two meaningful words shared
  ("Quran Kareem") let the model try even when search ranks other pages first; one shared word
  counts only if the reranker found something (≥ 0.001); none hands off with no model call.
  Urdu and Roman Urdu (the reranker can't score them): one shared word is enough, as it was for
  pinned docs, so in full mode more off-topic Urdu messages reach the model, which declines them
  (about $0.002 each).
- **Catalog noise is removed.** Headings found on a fifth of the documents ("Sort by:",
  "Recently Viewed Products") and a title suffix shared by half of them ("- Liberty Books") are left
  out; on liberty-books this halved the catalog (2,452 to 1,220 tokens).

## Settings (`cag:` in client.yaml)

| Key | Default | Meaning |
|---|---|---|
| `mode` | `auto` | `full`, `tiered`, or `auto` (full when the corpus fits `full_max_tokens`) |
| `full_max_tokens` | 30000 | auto threshold, and the cap on shelf 1 in full mode |
| `pinned` | `["faq*"]` | tiered mode: shelf 1 documents, in priority order |
| `max_tokens` | 12000 | tiered mode: cap on shelf 1 |
| `catalog_max_tokens` | 2500 | cap on shelf 2; over it, headings go first, then the last documents |
| `open_documents` | true | allow shelf 4 |
| `open_max_tokens` | 6000 | opened text per turn |
| `cache_ttl` | `1h` | prompt-cache lifetime. WhatsApp customers reply minutes apart: with `5m` most turns would re-write the cache (125% of input price) instead of reading it (10%). `1h` writes cost 200% but happen about once an hour |

## Why 30,000 tokens for "full"

Below it, sending everything is both cheaper to build and more accurate than retrieval: no
retrieval miss can hide a fact, and a cache read of 30k tokens on Sonnet costs $0.003. Above
it, three things grow together: the cold-cache write ($0.12 at 30k), the chance that a fact
sits in the middle of a long prompt, and the number of pages that only matter for one question
in a thousand (product pages, blog posts). The threshold is a setting: for a client with a
40k-token corpus that is mostly FAQ, raise `full_max_tokens` to 45000.

## Cost tracking

`cost_usd` now bills cache writes (`usage.cache_creation_input_tokens`) at 125% (5m) or 200%
(1h) of the input price; before this they were not counted at all, so the daily budget
under-counted every cold turn. Cache reads bill at 5% of input on Sonnet 5.5 and Opus 5.5 (10%
elsewhere). A turn's cost is the sum of all its model calls, kept even when a later call fails.

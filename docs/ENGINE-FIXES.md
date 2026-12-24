# Engine fixes: problems found and how they were fixed

December 2026. Each problem was found by testing real company sites (libertybooks.com,
karpovchessclub.com, bettercallbot.com) and measured before and after. Every fix is in the engine,
so it applies to every client. Numbers come from the golden evals (`wt eval run <id>`) and
benchmark scripts.

How the engine works today: [DATA-FLOW.md](DATA-FLOW.md).

---

## Summary

| # | Problem | Fix | Where |
|---|---|---|---|
| 1 | The right page was often not ranked first | Cross-encoder reranker | `rerank.py`, `retrieval.py` |
| 2 | Follow-ups ("who wrote it?") found nothing | Search with the previous question | `harness.py: search_query` |
| 3 | Search took 1-2 s | Reuse stored vectors | `store.py: similarities` |
| 4 | "who are you?" / "where are you located?" were handed off | Search such questions with the company's name | `retrieval.py: business_query` |
| 5 | Students were listed as coaches | Bare headings stay under their own section | `chunker.py: _sections` |
| 6 | Lists lost their context ("Features:" of what?) | Heading path at the top of every chunk | `chunker.py: _context` |
| 7 | API docs and PDFs ranked below web pages | Every chunk names the company | `chunker.py: _context` |
| 8 | A banner repeated on every page filled the search results | Identical chunks take one slot | `retrieval.py: _hybrid` |
| 9 | Placeholder "Lorem ipsum" text indexed | Dropped when loading | `loaders.py: clean_text` |
| 10 | "What do you offer?" answered partly | Auto-pin services, programs, admissions and the home page | `cag.py: AUTO_PIN` |
| 11 | Irrelevant chunks made the model refuse | Unrelated chunks are not sent | `harness.py` |
| 12 | The embedding model ignored the second half of chunks | Embed whole chunks in windows | `embed.py` |
| 13 | Chunks started mid-sentence | Overlap uses whole sentences | `chunker.py: _overlap_tail` |
| 14 | An empty live list caused a handoff | "Nothing is listed right now" | `live.py` |
| 15 | Greeting said "I'm Assistant", thanks got "Hi!", handoff said "our support line" | Fixed replies | `harness.py`, `prompts.py`, `guardrails.py` |

---

## Retrieval

### 1. The right page was often not first
**Problem.** Hybrid search (BM25 + vectors, RRF) put the right Liberty page first only 65% of
the time. Embedding similarity also could not tell answerable questions from off-topic ones:
7 of 17 answerable questions scored at or below an off-topic one.

**Fix.** A cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`, 80 MB) reads the question
and each of the 12 candidates together and orders them. For English questions its score decides
whether to answer: ≥ 0.02 answers, < 0.001 hands off without a model call, and in between the
similarity rule decides. It is English-only, so Urdu and Roman Urdu keep the similarity rule.

**Result.** Liberty hit@1 went from 0.65 to 1.00, MRR from 0.77 to 1.00, and refusal accuracy
from 0.95 to 1.00.

### 2. Follow-up questions found nothing
**Problem.** "Who is the author of it?" was searched on its own and matched nothing.

**Fix.** A message that points back ("it", "uska", "this"...) or has three or fewer content
words is searched together with the customer's previous question.

**Result.** The follow-up went from not found to rank 1.

### 3. Search was slow
**Problem.** Chunks found only by keyword had their vectors recomputed on every question
(0.9-2.0 s).

**Fix.** Their stored vectors are reused.

**Result.** Search takes 35-56 ms; with the reranker, about 1 s on a laptop.

### 4. The bot could not introduce itself
**Problem.** On karpovchessclub.com, "who are you?", "what do you do?", "what is this?" and
"where are you located?" were all handed to a person. The contact page has the address, yet the
reranker scored it 0.0001. The reranker learned from web searches, which name what they ask
about; "you" doesn't connect to any page.

What was tried:
- **Replacing "you" with the company's name:** right page 0.93-0.99, but off-topic questions
  also jumped ("help with my homework?" 0.96), because every chunk contains the name. It also
  breaks titles like "Me Before You".
- **"you" → "the company":** no improvement (0.0001). This model needs the actual name.

**Fix (`business_query`).**
- A question that addresses the business (you, your, aap, apka, tum, آپ...) gets a second query
  with the company's name added; the question itself is left untouched. "What is this?" or
  "ye kya hai" as a whole message becomes "what is <company>?".
- Candidates from the plain and the named query are interleaved (see #7), and the reranker
  scores against the named one.
- These questions need relevance ≥ 0.3 (`RERANK_ABOUT_US`). Answerable ones scored 0.55-0.9998,
  unrelated ones 0.005-0.97. The bar sits below every answerable question: a wrongly handed-off
  "where are you located?" costs more than one model call that ends in a polite refusal.

**Result.** Every Karpov introduction question is answered; off-topic ones are still handed off.

### 8. A repeated banner filled the search results
**Problem.** The "Ready to start your chess journey?" block appears on 9 of 11 Karpov pages and
took 5 of the 12 candidate slots.

**Fix.** Chunks whose text, after the heading line, is identical keep only their best-ranked
copy.

### 11. Irrelevant chunks made the model refuse
**Problem.** Found by the regression run on Liberty. "Can I return a book I bought in a sale?" was
refused 4 times in 4. The returns policy, which answers it, was in context (pinned), but four
product listings with reranker scores of about 0.000 were sent beside it.

| Sources sent | Result |
|---|---|
| all six candidates | refused 2/2 |
| only those with relevance ≥ 0.001 | answered correctly 2/2 |
| none | 1 answered, 1 refused |

**Fix.** For English questions, chunks the reranker scored below 0.001 are not sent to the model.

**Result.** Liberty refusal accuracy went back to 1.00.

---

## Chunking and indexing

### 5. Students listed as coaches (wrong answer)
**Problem.** The Karpov home page shows student and coach cards as headings with no text under
them. The chunker carried such empty headings into the next section, so the four students
landed under "Our Expert Coaches". Asked "who are your coaches?", the bot named the students.

**Fix.** A heading with no text is either:
- a **parent** (deeper headings follow), whose name goes into its children's heading path, or
- a **bare item**, listed as "- name" under its own parent heading.

A small section on a scraped page is merged only within its own topic; at a topic boundary it
goes back into the section before it.

### 6. Lists lost their context
**Problem.** A chunk read "Karpov Chess Academy > Features:", which doesn't say whose features.

**Fix.** The first line of every chunk is its heading path, up to three levels:
"Karpov Chess Academy > Our Services > On-Site Training at Academy > Features:".

### 7. API data and uploaded files ranked last
**Problem.** Fix #4 searches with the company's name. Web pages carry it in their title, but the
coach list loaded from the site's API ("Our coaches") and uploaded files ("price-list.pdf") do
not, so none of the 6 coach entries made the candidate list.

**Fix.**
- A chunk whose title lacks the company's name gets it ("Karpov Chess Academy - Our coaches").
- Candidates from the plain and the named query are interleaved, so neither search can crowd
  out the other.

**Result.** "Who are your coaches?" lists five coaches with their real titles (NM Shahzeb Khan,
Head Coach and Olympian; Omer Khan, FIDE Master...).

### 9. Placeholder text was indexed
**Fix.** Any line containing "lorem ipsum dolor sit amet" is dropped when documents load.

### 12. The embedding model ignored the second half of chunks
**Problem.** The embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) reads 128 tokens,
roughly 350-500 characters, and silently drops the rest. Chunks are up to 900 characters.

**Measurement** (`tail_bench.py`): take sentences from the start and the end of real chunks,
search for each, and check whether its chunk is in the top 6.

| Client | Cut at 128 tokens (start / end) | Windows, averaged | 500-char chunks | First window ×2 |
|---|---|---|---|---|
| liberty-books | 0.99 / **0.51** | 0.89 / **0.93** | 0.74 / 0.76 | 0.99 / 0.71 |
| better-call-bot | 0.94 / 0.74 | 0.89 / 0.91 | 0.94 / 0.85 | 0.93 / 0.88 |

**Fix.** Long chunks are embedded as ~320-character windows, each starting with the chunk's
heading line, and the windows are averaged into one vector. The embedder's name became
"…+windows", so existing indexes re-embed rather than mix old and new vectors.

**Trade-off.** Facts at the very start of a chunk are slightly diluted. Liberty's "What is your
WhatsApp number?" no longer ranks its page in the top 6; the bot still answers it because that
page is pinned.

### 13. Chunks started mid-sentence
**Problem.** The overlap repeated at the start of the next chunk was a raw 150-character cut
("…race to control the future"). It reads as noise to both search and the model.

**Fix.** The overlap is whole sentences only, and none if no whole sentence fits.

**Result.** Liberty went from 668 to 586 chunks.

---

## Answers and replies

### 10. "What do you offer?" answered partly
**Problem.** When a client's pins match nothing, the fallback pinned only about, FAQ, contact and
policy pages. The services and admissions pages, which answer a customer's first questions,
were left to search.

**Fix.** Auto-pin adds `*services*`, `*program*`, `*course*`, `*admission*`, `*pricing*`,
`*fees*`, `*plans*` and the home page (last, so it is the first dropped when over the cap).
"*services*" and "*fees*" are deliberate: "*service*" would pin long terms-of-service pages, and
"*fee*" would pin feedback pages.

### 14. An empty live list caused a handoff
**Problem.** Karpov's upcoming-tournaments API returns `[]` when nothing is scheduled. The live
block was dropped, so "any upcoming tournaments?" went to a person.

**Fix.** A fetch that succeeds but returns nothing says "(nothing is listed right now)". A fetch
that fails still falls back to the knowledge base.

### 15. Greeting, thanks and handoff text
- **Default bot name.** "Hi! I'm Assistant, X's assistant" became "Hi! Welcome to X. How can I
  help you today?". A named bot says "I'm Hana". The greeting never says "virtual assistant". The
  system prompt also stops saying "You are Assistant" (`Identity.named`, prompt v3).
- **Thanks and small talk.** "thank you" gets "You're welcome!" instead of a fresh greeting.
  "How are you?" and "aap kaise hain" get the greeting instead of a handoff.
- **Handoff without a contact.** When no human contact is set, the "reach us at …" sentence is
  left out instead of saying "our support line". A message would never be left empty.
- **Judge context.** The eval judge is told the bot chats on WhatsApp, so "here on WhatsApp" is
  no longer flagged as invented.

### 19. "Rs.1,916" handed off because the page says "Rs.1,916.00"
- **Problem.** The number check compared numbers as text. liberty-books lists prices as
  "Rs.1,916.00"; Sonnet wrote "Rs.1,916" and a correct answer about Quran editions was handed
  off ("numbers not in sources: 1,916, 2,340, 2,250, 3,596, 7,596").
- **Fix.** `guardrails._num_key` drops thousands commas and trailing decimal zeros on both sides,
  so 1,916 = 1,916.00 and 2.5 = 2.50. A different value (1,916.50) is still blocked.
- **Result.** The same question, rerun on Sonnet: answered with all five prices.

### 20. Cache writes were not billed
- **Problem.** `cost_usd` counted uncached input, cache reads and output, but not
  `cache_creation_input_tokens`. Every cold turn was under-counted (a 7.5k-token system prompt:
  $0.0326 real vs ~$0.002 recorded), so the daily budget and eval costs read low.
- **Fix.** Writes are billed at 125% (5-minute cache) or 200% (1-hour cache) of the input price.
  The cache lifetime is now `cag.cache_ttl`, default `1h` (see PROGRESSIVE-DISCLOSURE.md).
  Reads were billed at 10% of input; Sonnet 5.5 and Opus 5.5 charge 5% ($0.10 and $0.20 per 1M),
  so they are billed at that now. A turn sums the cost of every model call it made, even when a
  later call fails, and traces record the tokens of all of them.

### 21. One chunker for every kind of document
- **Problem.** A short FAQ answer on a web page was merged into its neighbour, a long one
  repeated part of itself across chunks, and a price list was packed like prose, a dozen rows to
  a chunk.
- **Fix.** Each document has a type. A client's `doc_types` globs win; otherwise its shape decides:
  at least 3 question headings making up half of all headings is `faq`; 60% table rows (or a CSV)
  is `table`; 70% of sections made of "- Field: value" lines is `list`; anything else is `text`,
  chunked as before.
  - `faq`: one question and answer per chunk. A long answer is split, and every part starts with
    the question.
  - `table`: short rows (up to 120 chars) in groups of at most 5, never across two tables or two
    sub-headings; a longer row is its own chunk.
  - `list`: one item (coach, product, event) per chunk with all its fields.
- **Result.** Over the 13 clients with documents, 154 documents stay `text` with identical chunks,
  4 are `faq` and 4 are `list`. None of them is a table document yet.
  Offline retrieval evals (hash embedder, no reranker) score the same before and after on the 5
  affected clients and liberty-books.
- **Limit.** Golden evals with the real embedder, reranker and model have not been rerun since.

### 22. Bad chunks were found only when a customer got a wrong answer
- **Problem.** "Students listed as coaches" was found by asking the bot.
- **Fix.** `review.py` lists every chunk with likely problems flagged, runs a test search through
  the harness's own gate (`answer_gate`, `select_passages`), and lets a person edit or exclude a
  chunk. Fixes are stored by content hash in `chunk_overrides.yaml` and re-applied on every Build.
- **Whole documents too.** In full mode every document is in the cached prompt, so removing a
  chunk from search alone would leave the bot reading it. `reviewed_text` applies the same
  overrides to the cached prompt, the catalog and opened documents.
- **Screen.** Stage 02 of the builder (`web/components/ChunkReview.tsx`), under the build animation.

---

## Results

| Golden eval | hit@k | refusals | key facts | faithfulness |
|---|---|---|---|---|
| liberty-books (20 cases), before | 0.65 hit@1 | 0.95 | – | – |
| liberty-books, after | 0.94 | 1.00 | 1.00 | 0.99 |
| karpov-chess-club (16 cases, new) | 0.89 | 1.00 | 1.00 | 0.99 |

The two retrieval misses ("WhatsApp number", "timings") are still answered correctly from pinned
pages. The offline tests cover the fixes (`uv run pytest`).

## Known limits
- **Grid layouts come out scrambled.** For example, Karpov's program timeline (months and rating
  ranges side by side) loses its order as text. Add such content as an uploaded document.
- **PDF tables** keep their structure only when Docling is installed (`uv sync --extra layout`).
- **The reranker is English-only.** Urdu and Roman Urdu use the similarity rule.
- **Off-topic "you" questions** ("can you help with my homework?") cost one model call
  (~$0.0015) before the polite handoff.

## After deploying
Chunks and vectors changed (chunker version 7: a chunker per document type). Rebuild every client after a
deploy: click **Build**, run `wt ingest <id>`, or set `WORKTOWN_RESEED=1` once.

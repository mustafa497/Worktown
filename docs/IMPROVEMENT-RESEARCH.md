# Are we using the best strategies? Research and measurements (December 2026)

This doc compares the engine's choices with current practice (web research, 2026-12-06) and with
measurements on this machine.

What was already fixed: [ENGINE-FIXES.md](ENGINE-FIXES.md). How the harness works:
[HARNESS.md](HARNESS.md).

## Verdict

| Area | What we do | Current practice | Verdict |
|---|---|---|---|
| Chunking | Heading-aware recursive split, ≤ 900 chars, heading path + company in every chunk, sentence-level overlap | Recursive splitting at ~512 tokens is the strongest default in 2026 benchmarks; semantic chunking wins on recall but loses on answer accuracy | **Good.** Keep it |
| Context per chunk | Heading path ("Company > Services > Features:") | Anthropic's Contextual Retrieval (an LLM writes context for each chunk) reports fewer retrieval failures | Ours is the free version. The LLM version would cost about $0.01–0.05 per company per Build. Only worth it if evals show misses |
| Embedding model | paraphrase-multilingual-MiniLM-L12-v2 (2019, 384-dim, reads 128 tokens), averaged over windows | Newer multilingual models score far higher on MTEB (Qwen3-Embedding-0.6B, harrier-oss-v1 small sizes, multilingual-e5) | **Weakest part.** It's small and fast, but old |
| Reranker | ms-marco-MiniLM-L-6 (English only) | Small multilingual rerankers now exist (bge-reranker-v2-m3 int8, jina-reranker-v2-multilingual, new 141M distilled models) | **Gap for Urdu and Roman Urdu**, which still use the weaker similarity rule |
| Prompt caching | Pinned docs in a byte-stable system prompt | Same as recommended (stable prefix first) | **Good.** Measured: about 4,800 tokens read from the cache on every turn after the first |
| Evals | Golden sets plus an AI judge, gated before going live | Same; also synthetic golden sets generated from the docs, checked by humans | Good, but 8 of 12 companies have no golden set (see "Next steps") |

## Latency: where the time goes (karpov-chess-club, 5 questions)

| Stage | Before | After the fix below |
|---|---|---|
| Embed the question | 25 ms | 9 ms |
| Hybrid search (keyword + vectors) | 76 ms | 34 ms |
| Search + reranker | **1,138 ms** | **254 ms** |
| Whole reply (with Sonnet) | median 3,710 ms | median 3,306 ms |

**Fixed: CPU thread fight.** The embedding model and the reranker each run on ONNX. After a run,
ONNX threads keep spinning on the CPU for a while, so the embedder's threads starved the
reranker that runs right after it: 12 candidates took 1.55 s instead of 0.64 s. Both models now
start with spinning off (`embed.onnx_no_spin`). Vectors and scores are unchanged, and the Karpov
retrieval eval is unchanged.

**What's left is the model call: about 2.5–3 s with Sonnet.**
- The first message after 5 quiet minutes is slower (7–10 s) because the cache has to be written again.
- Options, best value first:
  1. **Haiku as `models.small`, Sonnet as `models.large`.** The harness already retries hard
     questions on the large model. Expect roughly half the wait and a much lower cost per reply.
     Re-run each company's golden eval before switching.
  2. **Keep the cache warm.** Anthropic supports pre-warming and a 1-hour cache lifetime. That
     removes the slow first message after a quiet spell, at the price of paying for cache writes.
  3. **Streaming doesn't help WhatsApp**, which sends the reply as one message. It helps only the
     builder preview.

## Golden set for raffan-jiuce (20 questions, written 2026-12-06)

The knowledge base of `raffan-jiuce` is Searle's website (unilever.pk blocked the scraper). The
set has 16 answerable questions (contact, offices, factories, history, products, social work,
CEO, one in Roman Urdu) and 4 that must be refused (a price, home delivery, medical advice,
cricket). Two questions also check that the bot never repeats the site's template address in Los
Angeles.

| Run | Result | What it found |
|---|---|---|
| 1 | FAIL | Correct pages found for every question (hit@k 1.00), but "Who should I email about a business partnership?" was handed off: the reranker scored the contact page 0.0000 |
| 2 | FAIL | That question now answered; a correct factory answer was blocked by the number check ("E45" in the source) |
| 3 | **PASS** | hit@k 1.00, refusals 0.90, key facts 0.93, faithfulness 1.00, no forbidden text, $0.17 |

Engine fixes from these runs:
- **Pinned words count for English too.** Two or more meaningful words shared with a pinned doc let
  the model decide even when the reranker scores everything near zero (paraphrases such as
  "partnership" vs "Business Development").
- **Number check.** A number in the source counts even when glued to letters ("E45").

Still failing, both understood:
- **"Do you have a plant outside Pakistan?"** The reranker can't handle "outside" (a negation).
  It fills the top 6 with Pakistani plants, and the Belgium section is left out.
- **"What social work does your company do?"** The model wrote "50,000", which is in no document,
  so the number check blocked the reply. This is the harness doing its job.

Liberty Books after these changes: hit@k 0.94, refusals 0.95, key facts 1.00, faithfulness 0.98
(PASS). The one refusal miss ("Can I return a book I bought in a sale?") varies from run to run.

## Next steps, in order

1. **Starter golden set after every Build:** Claude writes about 15 questions from the company's
   pages, including refusals, for a human to check. Then show the eval live in the UI. 8 of 12
   companies currently have no tests.
2. **Try a multilingual reranker** on the golden sets: `BAAI/bge-reranker-v2-m3-int8` (0.57 GB) or
   `jinaai/jina-reranker-v2-base-multilingual` (1.1 GB). Both work with our library (fastembed).
   This closes the Urdu gap and may help paraphrases and negations. Watch RAM: this laptop and the
   Railway plan are tight.
3. **Try a newer embedding model** on the same sets: `Qwen/Qwen3-Embedding-0.6B-Q` (1.1 GB) or
   `jinaai/jina-embeddings-v3` (2.3 GB). Changing it re-embeds every company. Only adopt it if hit@k
   and refusals improve.
4. **Haiku first, Sonnet for hard questions** (see "Latency").

## Applied and measured (2026-12-06)

| Step | Result | Decision |
|---|---|---|
| 1. Starter golden sets + live eval | `wt eval generate <id>` / `POST /evals/generate` (Claude, $0.016–0.07 per company). Every key fact is checked word for word against the docs, and the expected page must be a real source. Stage 04 writes a set automatically when a company has none and shows each question being asked and graded live (`GET /evals/stream`) | **Shipped.** 11 of 12 companies now have a set (food-out has no documents) |
| 2. Multilingual reranker | Current MiniLM: hit@1 0.86, answer-vs-refuse AUC 0.89, ~0.3–0.8 s. bge-reranker-v2-m3-int8: 0.90 / 0.92, **5.7 s**. jina-reranker-v2-multilingual: 0.89 / 0.91, **6.6 s** (71 ranked questions, 5 golden sets, this laptop's CPU) | **Kept the current reranker.** About 4 points better is not worth 7–20× slower replies. Revisit on a GPU or a faster CPU |
| 3. Newer embedding model | Qwen3-Embedding-0.6B-Q: 883 ms per chunk window vs 30 ms, 1.3 s per question vs 10 ms, 1.1 GB download | **Kept the current model.** It's unusable at this speed on this hardware |
| 4. Haiku first, Sonnet backup | karpov PASS, raffan PASS, **liberty FAIL**: refusals 0.85, invented prices blocked by the number check, and the judge flagged extra claims. p50 2.5 s vs 3.3 s; cost about 10× lower | **Kept Sonnet** (also the owner's earlier choice). Haiku is an option for very cost-sensitive clients only after their own golden eval passes |

## Sources
- Embedding models: [Best Open-Source Embedding Models for RAG in 2026 (TigerData)](https://www.tigerdata.com/blog/finding-the-best-open-source-embedding-model-for-rag),
  [Best Embedding Models for RAG 2026 (PremAI)](https://www.premai.io/blog/best-embedding-models-for-rag-2026-ranked-by-mteb-score-cost-and-self-hosting/),
  [Best Embedding Models in 2026 (Mixpeek)](https://mixpeek.com/curated-lists/best-embedding-models)
- Chunking: [RAG Chunking Strategies: 2026 Benchmark Guide (PremAI)](https://www.premai.io/blog/rag-chunking-strategies-the-2026-benchmark-guide/),
  [Best Chunking Strategies for RAG 2026 (Firecrawl)](https://www.firecrawl.dev/blog/best-chunking-strategies-rag),
  [Upgrade the Retriever First (arXiv 2603.23533)](https://arxiv.org/pdf/2603.23533)
- Rerankers: [Horizon-Labs multilingual-reranker-small](https://huggingface.co/Horizon-Labs/multilingual-reranker-small),
  [Oxidizing Cross-Encoders (Qdrant)](https://qdrant.tech/blog/oxidizing-cross-encoders/),
  [HAKARI-Bench (arXiv 2606.22778)](https://arxiv.org/pdf/2606.22778)
- Latency and caching: [Prompt caching (Claude docs)](https://platform.claude.com/docs/en/build-with-claude/prompt-caching),
  [Don't Break the Cache (arXiv 2601.06007)](https://arxiv.org/pdf/2601.06007),
  [Latency optimization (OpenAI docs)](https://developers.openai.com/api/docs/guides/latency-optimization)
- Golden sets: [Synthetic data for RAG evaluation (Red Hat, 2026)](https://developers.redhat.com/articles/2026/02/23/synthetic-data-rag-evaluation-why-your-rag-system-needs-better-testing),
  [Know Your RAG (arXiv 2411.19710)](https://arxiv.org/pdf/2411.19710)

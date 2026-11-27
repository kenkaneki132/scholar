# 🎓 Scholar: a private research assistant with measurable retrieval

Ask questions across your PDFs and notes and get **cited answers**. Everything (PDF parsing, embeddings, search, reranking, answer extraction) runs **in your browser**: no server, no API key, and your documents never leave your machine.

What makes it more than a "chat with your PDF" demo is the **evaluation harness**. Scholar measures its own retrieval with Recall@k, MRR and nDCG across four retrieval strategies, so design choices are backed by numbers.

**Live:** https://kenkaneki132.github.io/scholar/ (click *Library → Load sample notes* for a 3-document demo corpus)

## Pipeline

```
PDF / .md / .txt ─► text extraction (PDF.js) ─► chunking (sentence-aware or fixed window)
   ─► BM25 index  ┐
   ─► bge-small embeddings (cached in IndexedDB) ┘─► hybrid retrieval (Reciprocal Rank Fusion)
   ─► cross-encoder rerank (ms-marco-MiniLM) ─► reader (DistilBERT-SQuAD) extracts the exact answer span
   ─► answer + context + supporting evidence, every claim cited to document · section/page
```

| Stage | Choice | Why |
|---|---|---|
| Chunking | sentence-aware packing (or fixed windows with overlap) | never cuts sentences; size is configurable |
| Lexical | BM25 (k1 = 1.4, b = 0.75) | exact terms, error codes, rare words |
| Dense | `bge-small-en-v1.5`, CLS pooling, query instruction prefix | paraphrases and synonyms |
| Fusion | Reciprocal Rank Fusion (k = 60) | rank-based, so BM25 and cosine scores need no calibration |
| Rerank | `ms-marco-MiniLM-L-6-v2` cross-encoder on the top 20 | precise, but too slow for a whole corpus |
| Reader | `distilbert-base-cased-distilled-squad` on the top 2 passages | extracts the answer span (retriever-reader, as in DrQA) |

## Evaluation (the interesting part)

The **Evaluate** tab runs every retrieval mode on the same query sets:

- **Synthetic keyword queries:** generated from your own chunks (the rarest words of a salient sentence). The source chunk is the ground truth. These work on any corpus you load.
- **Paraphrased questions:** 20 hand-written questions for the sample notes that deliberately avoid the passage's wording (e.g. *"Why might the newest data disappear if the primary machine dies?"* → *"a leader crash can lose the most recent writes"*).

Results on the sample notes (20 chunks, sentence-aware, 120 words):

**Paraphrased questions** (20 hand-written):

| Mode | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| Keyword (BM25) | 70% | 85% | 90% | 0.766 | 0.798 |
| Semantic (bge-small) | 75% | 100% | 100% | 0.842 | 0.881 |
| Hybrid (RRF) | 80% | 95% | 100% | 0.869 | 0.900 |
| **Hybrid + rerank** | **85%** | **100%** | **100%** | **0.925** | **0.945** |

**Synthetic keyword queries** (18 generated): every mode scores **100%** on every metric.

Two lessons the harness makes visible:

1. **Synthetic keyword queries are too easy.** Their words are copied from the passage, so even plain BM25 is perfect and the modes look identical. Teams that evaluate RAG only on generated queries over-trust lexical search and miss real differences.
2. **Paraphrases separate the modes.** Each stage adds measurable quality (BM25 → semantic → fusion → rerank: MRR 0.77 → 0.84 → 0.87 → 0.93). Reranking costs about 70× more latency than fusion, which is the real trade-off to tune.

The harness also caught a bug during development: a cache helper returned the IndexedDB request object for missing keys, so chunks were silently never embedded and semantic search scored 5% Recall@1. A fresh out-of-app run scored 75%, which isolated the cache layer; the fix is in `src/db.js`.

## Design notes

- **Why a reader?** Choosing answer sentences by similarity to the question tends to return sentences that *restate the problem*, because the question resembles them. A SQuAD-trained reader is trained to find the span that *answers* it. On *"How can a client safely repeat a charge request without billing someone twice?"*, sentence similarity picked *"a blind retry can charge a customer twice"*, while the reader returns **"An idempotency key"** with its explanation.
- **Caching:** embeddings are keyed by model, chunking settings and chunk ID in IndexedDB, so reloading or re-indexing is instant.
- **Responsiveness:** embedding runs in batches of 8 with yields to the event loop, with progress shown.

## Run it on a new machine

**Requirements:** a recent Chrome or Edge (the browsers it was tested in), any static web server, and **Node.js 20+** for the tests. There is no `npm install`, no API key and no build step: the app is plain HTML and JavaScript, and it loads [transformers.js](https://github.com/huggingface/transformers.js) 3.8.1 and [PDF.js](https://mozilla.github.io/pdf.js/) 5.4 from the jsDelivr CDN.

```bash
git clone https://github.com/kenkaneki132/scholar.git
cd scholar
npx serve .                 # or: python -m http.server 8080
# open the address it prints
npm test                    # 18 tests (node:test), zero dependencies
```

The first question downloads three small models (embeddings, reranker and reader, a little over 100 MB together) and caches them in the browser; after that Scholar works offline. Your documents and their embeddings are stored in IndexedDB on your machine.

**What the tests cover:** Tokenization, both chunking strategies (sentence integrity, overlap, page tracking), Markdown sectioning, BM25 ranking and IDF, exact dense top-k, RRF math, Recall/MRR/nDCG, deterministic synthetic query generation (BM25 must retrieve their sources), resolution of all 20 labeled questions under both chunkers, extractive answers (lexical, semantic and windowed, without overlap), and reader span selection.

**Deploy:** push to GitHub and set *Settings → Pages → Source: GitHub Actions*. `.github/workflows/pages.yml` runs the tests on every push and pull request and publishes the folder when they pass.

## Limitations

- The reader extracts spans; it does not synthesize answers across documents. A generative LLM step could be added behind an optional API key.
- Scanned PDFs need OCR (not included).
- In-browser inference is CPU/WebAssembly by default, so reranking plus reading adds seconds per question on slow machines.

## License

MIT

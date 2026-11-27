// Scholar retrieval core: chunking, BM25, dense top-k, rank fusion, extractive answers.
// Pure (no DOM, no model), so every stage is unit-testable. Embeddings are passed in as Float32Arrays.

// ── text utils ───────────────────────────────────────────────────────────────
export const STOP = new Set(('a an and are as at be but by for from has have he her his i if in into is it its of on or our she so that the their them then there these they this to was we were what when where which who why will with you your not no can could should would do does did been being than also such may might must how about over more most other some any each both few only own same very just').split(' '));
const stem = (w) => (w.length > 4 ? w.replace(/(ingly|edly|ing|ed|ies|es|s)$/, (m) => (m === 'ies' ? 'y' : '')) : w);
export const tokenize = (s) => (s.toLowerCase().match(/[a-z0-9]+(?:[-'][a-z0-9]+)*/g) || []).filter((w) => !STOP.has(w) && w.length > 1).map(stem);
export const sentences = (text) => text.replace(/\s+/g, ' ').split(/(?<=[.!?])\s+(?=[A-Z0-9("'])/).map((s) => s.trim()).filter(Boolean);

// ── document parsing ─────────────────────────────────────────────────────────
/** Splits Markdown into sections (one "page" per heading) so citations can name the section. */
export function markdownToPages(md) {
  const pages = [], labels = [];
  let title = null, buf = [];
  const flush = () => { const t = buf.join(' ').replace(/\s+/g, ' ').trim(); if (t) { pages.push(t); labels.push(title || 'Introduction'); } buf = []; };
  for (const line of md.split(/\r?\n/)) {
    const h = line.match(/^#{1,6}\s+(.*)$/);
    if (h) { flush(); title = h[1].trim(); continue; }
    buf.push(line.replace(/^[-*]\s+/, '').replace(/[*_`]/g, ''));
  }
  flush();
  return { pages, labels };
}

/**
 * Maps hand-labeled questions ({question, answer: exact passage substring}) to the chunk that
 * contains the answer under the current chunking, so labels survive changes to chunk settings.
 */
export function resolveLabeled(queries, chunks) {
  const norm = (s) => s.toLowerCase().replace(/\s+/g, ' ');
  return queries.map((q) => ({ query: q.question, relevant: chunks.find((c) => norm(c.text).includes(norm(q.answer)))?.id || null }))
    .filter((q) => q.relevant);
}

// ── chunking ─────────────────────────────────────────────────────────────────
/**
 * Splits pages into chunks.
 * strategy 'fixed': windows of `size` words with `overlap` words of overlap.
 * strategy 'sentence': packs whole sentences up to `size` words (never splits a sentence unless it alone exceeds size).
 * @param {{docId:string, title:string, pages:string[]}} doc
 */
export function chunkDocument(doc, { strategy = 'sentence', size = 180, overlap = 40 } = {}) {
  const chunks = [];
  doc.pages.forEach((pageText, p) => {
    if (!pageText.trim()) return;
    if (strategy === 'fixed') {
      const words = pageText.split(/\s+/).filter(Boolean);
      for (let i = 0; i < words.length; i += Math.max(1, size - overlap)) {
        chunks.push(words.slice(i, i + size).join(' '));
        if (i + size >= words.length) break;
      }
    } else {
      let buf = [];
      let n = 0;
      for (const s of sentences(pageText)) {
        const w = s.split(' ').length;
        if (n + w > size && buf.length) { chunks.push(buf.join(' ')); buf = []; n = 0; }
        buf.push(s); n += w;
      }
      if (buf.length) chunks.push(buf.join(' '));
    }
    // record page for each new chunk
    for (let k = chunks.length - 1; k >= 0 && typeof chunks[k] === 'string'; k--) chunks[k] = { text: chunks[k], page: p + 1 };
  });
  return chunks.map((c, i) => ({ id: `${doc.docId}#${i}`, docId: doc.docId, title: doc.title, page: c.page, text: c.text }));
}

// ── BM25 ─────────────────────────────────────────────────────────────────────
export class BM25 {
  constructor({ k1 = 1.4, b = 0.75 } = {}) { Object.assign(this, { k1, b }); this.docs = []; this.df = new Map(); this.totalLen = 0; }
  add(id, text) {
    const toks = tokenize(text);
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    for (const t of tf.keys()) this.df.set(t, (this.df.get(t) || 0) + 1);
    this.docs.push({ id, tf, len: toks.length });
    this.totalLen += toks.length;
  }
  idf(t) { const n = this.docs.length, d = this.df.get(t) || 0; return Math.log(1 + (n - d + 0.5) / (d + 0.5)); }
  search(query, k = 10) {
    const q = [...new Set(tokenize(query))];
    const avg = this.totalLen / Math.max(1, this.docs.length);
    const scored = [];
    for (const d of this.docs) {
      let s = 0;
      for (const t of q) {
        const f = d.tf.get(t);
        if (f) s += this.idf(t) * (f * (this.k1 + 1)) / (f + this.k1 * (1 - this.b + (this.b * d.len) / avg));
      }
      if (s > 0) scored.push({ id: d.id, score: s });
    }
    return scored.sort((a, b) => b.score - a.score).slice(0, k);
  }
}

// ── dense retrieval ──────────────────────────────────────────────────────────
/** Exact top-k by dot product over L2-normalized vectors (= cosine). */
export function denseSearch(queryVec, vectors, ids, k = 10) {
  const out = [];
  for (let i = 0; i < vectors.length; i++) {
    const v = vectors[i];
    let s = 0;
    for (let j = 0; j < v.length; j++) s += v[j] * queryVec[j];
    out.push({ id: ids[i], score: s });
  }
  return out.sort((a, b) => b.score - a.score).slice(0, k);
}

/** Reciprocal Rank Fusion (Cormack et al. 2009): score = Σ 1 / (k + rank). */
export function rrf(lists, { k = 60, limit = 10 } = {}) {
  const m = new Map();
  for (const list of lists) list.forEach((r, i) => m.set(r.id, (m.get(r.id) || 0) + 1 / (k + i + 1)));
  return [...m.entries()].map(([id, score]) => ({ id, score })).sort((a, b) => b.score - a.score).slice(0, limit);
}

// ── evaluation ───────────────────────────────────────────────────────────────
/**
 * Builds synthetic evaluation queries from the corpus: for a sample of chunks, take the most
 * information-dense sentence and turn it into a query by dropping stop-words and shuffling-free
 * keyword selection. Ground truth = the source chunk. Deterministic for a given seed.
 */
export function syntheticQueries(chunks, { n = 40, seed = 1, minWords = 8 } = {}) {
  let s = seed >>> 0 || 1;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const df = new Map();
  for (const c of chunks) for (const t of new Set(tokenize(c.text))) df.set(t, (df.get(t) || 0) + 1);
  const pool = chunks.filter((c) => c.text.split(' ').length >= 30);
  const picked = [];
  const used = new Set();
  while (picked.length < Math.min(n, pool.length) && used.size < pool.length) {
    const c = pool[Math.floor(rand() * pool.length)];
    if (used.has(c.id)) continue;
    used.add(c.id);
    const best = sentences(c.text).filter((x) => x.split(' ').length >= minWords)
      .map((x) => ({ x, w: tokenize(x).reduce((a, t) => a + Math.log(chunks.length / (df.get(t) || 1)), 0) }))
      .sort((a, b) => b.w - a.w)[0];
    if (!best) continue;
    // keep the 6 rarest content words, in original order: a terse, search-like query
    const toks = best.x.toLowerCase().match(/[a-z0-9]+(?:[-'][a-z0-9]+)*/g).filter((w) => !STOP.has(w) && w.length > 2);
    const ranked = [...new Set(toks)].sort((a, b) => (df.get(stem(a)) || 0) - (df.get(stem(b)) || 0)).slice(0, 6);
    const query = toks.filter((w, i) => ranked.includes(w) && toks.indexOf(w) === i).join(' ');
    if (query.split(' ').length >= 3) picked.push({ query, relevant: c.id, sentence: best.x });
  }
  return picked;
}

/** recall@k, MRR@k and nDCG@k for single-relevant-item queries. */
export function evaluate(results, k = 10) {
  let hit1 = 0, hit5 = 0, hitk = 0, mrr = 0, ndcg = 0;
  for (const { ranked, relevant } of results) {
    const r = ranked.slice(0, k).findIndex((x) => x === relevant);
    if (r === 0) hit1++;
    if (r >= 0 && r < 5) hit5++;
    if (r >= 0) { hitk++; mrr += 1 / (r + 1); ndcg += 1 / Math.log2(r + 2); }
  }
  const n = results.length || 1;
  return { n: results.length, recall1: hit1 / n, recall5: hit5 / n, [`recall${k}`]: hitk / n, mrr: mrr / n, ndcg: ndcg / n };
}

// ── answering ────────────────────────────────────────────────────────────────
/**
 * Extractive answer: scores sentences from the top chunks by query-term overlap (IDF-weighted via
 * the BM25 index) plus a small bonus for higher-ranked chunks, returns the best sentences with citations.
 */
/**
 * Picks the reader's best span across passages and returns it with the sentence that contains it.
 * readings: [{answer, score, chunk}] from a SQuAD-style QA model run on each passage.
 */
export function bestSpan(readings, { minScore = 0.05 } = {}) {
  const ok = readings.filter((r) => r.answer && r.answer.trim().length > 1 && r.score >= minScore).sort((a, b) => b.score - a.score);
  if (!ok.length) return null;
  const r = ok[0];
  const sentence = sentences(r.chunk.text).find((s) => s.includes(r.answer.trim())) || r.answer.trim();
  return { answer: r.answer.trim(), score: r.score, sentence, chunk: r.chunk };
}

/** Candidate answer units: windows of `size` consecutive sentences (size 1 = single sentences). */
export function answerUnits(text, size = 1) {
  const s = sentences(text);
  if (size <= 1 || s.length <= 1) return s.map((x, i) => ({ text: x, from: i, to: i }));
  const out = [];
  for (let i = 0; i + size <= s.length; i++) out.push({ text: s.slice(i, i + size).join(' '), from: i, to: i + size - 1 });
  return out;
}

export function extractAnswer(query, rankedChunks, bm25, { maxSentences = 3, semantic = null, minScore = 0.15, window = 1 } = {}) {
  // `semantic`: optional Map(unit text → similarity with the query). Paraphrased questions share
  // few words with their answers, so lexical overlap alone picks the wrong sentences. With window > 1,
  // units are runs of consecutive sentences, so an answer like "X solves this. It works by…" keeps its context.
  const q = new Set(tokenize(query));
  const cands = [];
  rankedChunks.forEach((c, rank) => {
    for (const u of answerUnits(c.text, window)) {
      const toks = new Set(tokenize(u.text));
      let lex = 0;
      for (const t of q) if (toks.has(t)) lex += bm25 ? bm25.idf(t) : 1;
      cands.push({ sentence: u.text, from: u.from, to: u.to, lex, sem: semantic?.get(u.text) ?? null, rank, cite: { id: c.id, title: c.title, page: c.page, n: rank + 1 } });
    }
  });
  const maxLex = Math.max(1e-9, ...cands.map((c) => c.lex));
  // embedding similarities live in a narrow band (BGE: ~0.5–0.9), so rescale them across candidates
  const sems = cands.map((c) => c.sem).filter((v) => v != null);
  const [sMin, sMax] = sems.length ? [Math.min(...sems), Math.max(...sems)] : [0, 1];
  for (const c of cands) {
    const lexN = c.lex / maxLex;
    const semN = c.sem == null ? null : sMax > sMin ? (c.sem - sMin) / (sMax - sMin) : 1;
    const base = semN == null ? lexN : 0.3 * lexN + 0.7 * semN;
    c.score = base * (1 - Math.min(c.rank, 5) * 0.15);              // prefer the best-ranked passages
  }
  const picked = [];
  for (const c of cands.filter((x) => x.score >= minScore).sort((a, b) => b.score - a.score)) {
    // skip duplicates and windows that overlap an already chosen window in the same chunk
    if (picked.some((p) => p.sentence === c.sentence || (p.cite.id === c.cite.id && c.from <= p.to && p.from <= c.to))) continue;
    picked.push(c);
    if (picked.length >= maxSentences) break;
  }
  return picked.map(({ sentence, score, cite }) => ({ sentence, score, cite }));
}

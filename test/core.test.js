import { test } from 'node:test';
import assert from 'node:assert/strict';
import { tokenize, sentences, chunkDocument, BM25, denseSearch, rrf, syntheticQueries, evaluate, extractAnswer } from '../src/core.js';

const DOC = {
  docId: 'd1', title: 'Systems notes',
  pages: [
    'Idempotency keys make payment retries safe. The server stores the result of the first request. A retry with the same key returns the stored result instead of charging twice. ' +
    'Exponential backoff spaces retries further apart. Jitter prevents synchronized retry storms across many clients.',
    'Raft elects a leader that replicates a log to followers. A write commits once a majority acknowledges it. Leader election uses randomized timeouts to avoid split votes.',
    '',
  ],
};

test('tokenize lowercases, drops stop words and stems', () => {
  assert.deepEqual(tokenize('The Retries are STORED in Redis'), ['retry', 'stor', 'redi']);
});

test('sentences split on terminal punctuation', () => {
  assert.equal(sentences('One two three. Four five six! Seven?').length, 3);
});

test('sentence chunking keeps sentences whole, tracks pages and skips empty pages', () => {
  const c = chunkDocument(DOC, { strategy: 'sentence', size: 30 });
  assert.ok(c.length >= 3);
  for (const ch of c) assert.match(ch.text, /[.!?]$/);
  assert.deepEqual([...new Set(c.map((x) => x.page))], [1, 2]);
  assert.equal(c[0].id, 'd1#0');
});

test('fixed chunking respects size and overlap', () => {
  const words = Array.from({ length: 100 }, (_, i) => `w${i}`).join(' ');
  const c = chunkDocument({ docId: 'x', title: 'x', pages: [words] }, { strategy: 'fixed', size: 40, overlap: 10 });
  assert.equal(c.length, 3);                         // starts at 0, 30, 60 (the last window reaches the end)
  assert.equal(c[1].text.split(' ')[0], 'w30');
  assert.equal(c[0].text.split(' ').length, 40);
});

test('BM25 ranks the chunk that contains the query terms first', () => {
  const chunks = chunkDocument(DOC, { size: 30 });
  const bm = new BM25();
  chunks.forEach((c) => bm.add(c.id, c.text));
  const top = bm.search('leader election timeouts', 3);
  assert.match(chunks.find((c) => c.id === top[0].id).text, /election/);
  assert.deepEqual(bm.search('quantum chromodynamics'), []);
  assert.ok(bm.idf('raft') > bm.idf('retry'));         // rarer term → higher idf
});

test('denseSearch returns exact cosine top-k for normalized vectors', () => {
  const v = [[1, 0], [0, 1], [Math.SQRT1_2, Math.SQRT1_2]];
  const r = denseSearch([1, 0], v, ['a', 'b', 'c'], 2);
  assert.deepEqual(r.map((x) => x.id), ['a', 'c']);
});

test('RRF rewards items ranked well by both lists', () => {
  const fused = rrf([[{ id: 'a' }, { id: 'b' }, { id: 'c' }], [{ id: 'b' }, { id: 'd' }, { id: 'a' }]]);
  assert.equal(fused[0].id, 'b');           // ranks 2 and 1
  assert.equal(fused[1].id, 'a');           // ranks 1 and 3
  assert.ok(Math.abs(fused[0].score - (1 / 62 + 1 / 61)) < 1e-12);
});

test('evaluate computes recall@k, MRR and nDCG', () => {
  const m = evaluate([{ ranked: ['x', 'a'], relevant: 'a' }, { ranked: ['b'], relevant: 'b' }, { ranked: ['c', 'd'], relevant: 'z' }], 10);
  assert.equal(m.recall1, 1 / 3);
  assert.equal(m.recall10, 2 / 3);
  assert.ok(Math.abs(m.mrr - (0.5 + 1) / 3) < 1e-12);
  assert.ok(Math.abs(m.ndcg - (1 / Math.log2(3) + 1) / 3) < 1e-12);
});

test('syntheticQueries are deterministic, terse and point at their source chunk', () => {
  const long = { docId: 'L', title: 'L', pages: Array.from({ length: 6 }, (_, p) => `Topic ${p} covers subject${p} alpha${p} beta${p} in depth. ` + 'Filler words repeat here to pad the page with common content. '.repeat(4) + `Unique marker zeta${p} appears with gamma${p} and delta${p} on page ${p}.`) };
  const chunks = chunkDocument(long, { size: 200 });
  const q1 = syntheticQueries(chunks, { n: 4, seed: 3 });
  assert.deepEqual(q1, syntheticQueries(chunks, { n: 4, seed: 3 }));
  assert.equal(q1.length, 4);
  for (const q of q1) {
    assert.ok(q.query.split(' ').length <= 6);
    assert.ok(chunks.some((c) => c.id === q.relevant));
  }
  // BM25 should retrieve the source chunk for these keyword queries
  const bm = new BM25(); chunks.forEach((c) => bm.add(c.id, c.text));
  const m = evaluate(q1.map((q) => ({ ranked: bm.search(q.query, 10).map((r) => r.id), relevant: q.relevant })));
  assert.ok(m.recall5 >= 0.75);
});

test('extractAnswer picks the most relevant sentences with citations', () => {
  const chunks = chunkDocument(DOC, { size: 30 });
  const bm = new BM25(); chunks.forEach((c) => bm.add(c.id, c.text));
  const ranked = bm.search('what does a retry with the same idempotency key return', 3).map((r) => chunks.find((c) => c.id === r.id));
  const ans = extractAnswer('what does a retry with the same idempotency key return', ranked, bm);
  assert.match(ans[0].sentence, /same key returns the stored result/);
  assert.deepEqual(Object.keys(ans[0].cite).sort(), ['id', 'n', 'page', 'title']);
  assert.equal(new Set(ans.map((a) => a.sentence)).size, ans.length);
});

import { markdownToPages, resolveLabeled } from '../src/core.js';
import { readFileSync } from 'node:fs';

test('markdownToPages splits on headings and strips markup', () => {
  const { pages, labels } = markdownToPages('# Title\nIntro **bold** text.\n\n## Part A\n- item one\n- item two\n## Empty\n## Part B\nMore `code` here.');
  assert.deepEqual(labels, ['Title', 'Part A', 'Part B']);
  assert.equal(pages[0], 'Intro bold text.');
  assert.equal(pages[1], 'item one item two');
  assert.equal(pages[2], 'More code here.');
});

test('every labeled sample question resolves to a chunk under both chunking strategies', () => {
  const queries = JSON.parse(readFileSync(new URL('../samples/queries.json', import.meta.url)));
  for (const strategy of ['sentence', 'fixed']) {
    const chunks = ['distributed-systems', 'rag-design', 'llm-agents'].flatMap((name) => {
      const { pages } = markdownToPages(readFileSync(new URL(`../samples/${name}.md`, import.meta.url), 'utf8'));
      return chunkDocument({ docId: name, title: name, pages }, { strategy, size: 120, overlap: 30 });
    });
    const resolved = resolveLabeled(queries, chunks);
    // fixed windows can split an answer phrase across a boundary; sentence chunks never do
    if (strategy === 'sentence') assert.equal(resolved.length, queries.length);
    else assert.ok(resolved.length >= queries.length - 3, `${resolved.length}/${queries.length}`);
  }
});

test('extractAnswer uses semantic similarity when provided (paraphrased question)', () => {
  const chunks = chunkDocument(DOC, { size: 60 });
  const bm = new BM25(); chunks.forEach((c) => bm.add(c.id, c.text));
  const q = 'how do you avoid double billing when repeating a payment';
  const target = 'A retry with the same key returns the stored result instead of charging twice.';
  const semantic = new Map(chunks.flatMap((c) => c.text.split(/(?<=[.!?])\s+/)).map((s) => [s, s === target ? 0.82 : 0.3]));
  const withSem = extractAnswer(q, [chunks[0]], bm, { semantic, maxSentences: 1 });
  assert.equal(withSem[0].sentence, target);
  assert.equal(withSem[0].cite.n, 1);
});

test('extractAnswer drops sentences below the relevance floor', () => {
  const chunks = chunkDocument(DOC, { size: 60 });
  const bm = new BM25(); chunks.forEach((c) => bm.add(c.id, c.text));
  assert.deepEqual(extractAnswer('zebra migration patterns', chunks, bm), []);
});

import { answerUnits } from '../src/core.js';

test('answerUnits builds sliding sentence windows', () => {
  const u = answerUnits('One two three. Four five six. Seven eight nine.', 2);
  assert.deepEqual(u.map((x) => [x.from, x.to]), [[0, 1], [1, 2]]);
  assert.equal(u[0].text, 'One two three. Four five six.');
  assert.equal(answerUnits('Only one sentence here.', 2).length, 1);
});

test('windowed answers never overlap within a chunk', () => {
  const chunks = chunkDocument(DOC, { size: 60 });
  const bm = new BM25(); chunks.forEach((c) => bm.add(c.id, c.text));
  const ans = extractAnswer('retry key stored result charging', [chunks[0]], bm, { window: 2, maxSentences: 3, minScore: 0 });
  const sents = ans.flatMap((a) => a.sentence.split(/(?<=\.)\s+/));
  assert.equal(new Set(sents).size, sents.length);
});

import { bestSpan } from '../src/core.js';

test('bestSpan picks the highest-confidence span and its sentence', () => {
  const c1 = { id: 'a', text: 'Networks fail. An idempotency key solves this problem for retries.' };
  const c2 = { id: 'b', text: 'Raft elects a leader.' };
  const b = bestSpan([{ answer: 'a leader', score: 0.2, chunk: c2 }, { answer: ' An idempotency key ', score: 0.7, chunk: c1 }]);
  assert.equal(b.answer, 'An idempotency key');
  assert.equal(b.sentence, 'An idempotency key solves this problem for retries.');
  assert.equal(b.chunk.id, 'a');
});

test('bestSpan returns null when the reader is not confident', () => {
  assert.equal(bestSpan([{ answer: 'x', score: 0.9, chunk: { text: 'x' } }, { answer: 'maybe', score: 0.01, chunk: { text: 'maybe' } }]), null);
});

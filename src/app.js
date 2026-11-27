import { chunkDocument, markdownToPages, BM25, denseSearch, rrf, extractAnswer, answerUnits, bestSpan, syntheticQueries, resolveLabeled, evaluate, tokenize, sentences as sentencesOf } from './core.js';
import * as db from './db.js';

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const PDFJS = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@5.4.394/build/pdf.min.mjs';
const PDF_WORKER = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@5.4.394/build/pdf.worker.min.mjs';
const EMB_MODEL = 'Xenova/bge-small-en-v1.5';
const RERANK_MODEL = 'Xenova/ms-marco-MiniLM-L-6-v2';
const READER_MODEL = 'Xenova/distilbert-base-cased-distilled-squad';
const QUERY_PREFIX = 'Represent this sentence for searching relevant passages: ';   // BGE query instruction
const SAMPLES = ['distributed-systems', 'rag-design', 'llm-agents'];
const MODES = [['bm25', 'Keyword (BM25)'], ['dense', 'Semantic'], ['hybrid', 'Hybrid (RRF)'], ['hybrid-rerank', 'Hybrid + rerank']];

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const tick = () => new Promise((r) => setTimeout(r, 0));

let docs = [], chunks = [], byId = new Map(), bm25 = new BM25(), vectors = [], ids = [];
let lib, embedder, reranker, reader;

// ── models ───────────────────────────────────────────────────────────────────
function progressReporter(label, el) {
  const files = new Map();
  return (p) => {
    if (p.status !== 'progress' || !p.total) return;
    files.set(p.file, p);
    const done = [...files.values()].reduce((a, f) => a + f.loaded, 0), total = [...files.values()].reduce((a, f) => a + f.total, 0);
    el.textContent = `Downloading ${label} ${(done / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB (first time only)`;
  };
}
async function getEmbedder() {
  lib ??= await import(TRANSFORMERS);
  embedder ??= await lib.pipeline('feature-extraction', EMB_MODEL, { progress_callback: progressReporter('embedding model', $('#status')) });
  return embedder;
}
async function getReranker() {
  lib ??= await import(TRANSFORMERS);
  if (!reranker) {
    const progress_callback = progressReporter('reranker', $('#status'));
    const [tokenizer, model] = await Promise.all([
      lib.AutoTokenizer.from_pretrained(RERANK_MODEL),
      lib.AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, { progress_callback }),
    ]);
    reranker = { tokenizer, model };
  }
  return reranker;
}
async function getReader() {
  lib ??= await import(TRANSFORMERS);
  reader ??= await lib.pipeline('question-answering', READER_MODEL, { progress_callback: progressReporter('reader model', $('#status')) });
  return reader;
}
async function embed(texts) {
  const e = await getEmbedder();
  const out = await e(texts, { pooling: 'cls', normalize: true });
  const [n, d] = out.dims;
  return Array.from({ length: n }, (_, i) => out.data.slice(i * d, (i + 1) * d));
}
async function rerank(query, cands) {
  const { tokenizer, model } = await getReranker();
  const inputs = tokenizer(new Array(cands.length).fill(query), { text_pair: cands.map((c) => c.text), padding: true, truncation: true });
  const { logits } = await model(inputs);
  return cands.map((c, i) => ({ id: c.id, score: logits.data[i] })).sort((a, b) => b.score - a.score);
}

// ── index ────────────────────────────────────────────────────────────────────
const settings = () => ({ strategy: $('#strategy').value, size: +$('#size').value, overlap: Math.round(+$('#size').value / 4) });
const settingsKey = () => { const s = settings(); return `${s.strategy}-${s.size}`; };

async function rebuild() {
  const s = settings();
  chunks = docs.flatMap((d) => chunkDocument(d, s).map((c) => ({ ...c, label: d.labels?.[c.page - 1] || `p. ${c.page}` })));
  byId = new Map(chunks.map((c) => [c.id, c]));
  bm25 = new BM25();
  chunks.forEach((c) => bm25.add(c.id, c.text));
  ids = chunks.map((c) => c.id);
  vectors = new Array(chunks.length);
  renderLibrary();
  if (!chunks.length) return;

  // embeddings: reuse cached vectors, compute the rest in small batches so the UI stays responsive
  const key = (c) => `${EMB_MODEL}|${settingsKey()}|${c.id}`;
  const missing = [];
  for (let i = 0; i < chunks.length; i++) {
    const v = await db.getVector(key(chunks[i])).catch(() => null);
    if (v instanceof Float32Array && v.length) vectors[i] = v; else missing.push(i);
  }
  if (!missing.length) { setStatus(`Ready · ${chunks.length} chunks indexed`); return; }
  $('#indexing').hidden = false;
  $('#prog').max = missing.length;
  for (let b = 0; b < missing.length; b += 8) {
    const batch = missing.slice(b, b + 8);
    const vs = await embed(batch.map((i) => chunks[i].text));
    batch.forEach((i, j) => { vectors[i] = vs[j]; });
    await db.putVectors(batch.map((i, j) => [key(chunks[i]), vs[j]])).catch(() => {});
    $('#prog').value = Math.min(missing.length, b + 8);
    $('#progLabel').textContent = `Embedding ${Math.min(missing.length, b + 8)} / ${missing.length} chunks…`;
    await tick();
  }
  $('#indexing').hidden = true;
  setStatus(`Ready · ${chunks.length} chunks indexed`);
}

// ── retrieval ────────────────────────────────────────────────────────────────
async function retrieve(query, mode, k = 10) {
  if (mode === 'bm25') return bm25.search(query, k);
  const [qv] = await embed([QUERY_PREFIX + query]);
  const dense = denseSearch(qv, vectors, ids, 50);
  if (mode === 'dense') return dense.slice(0, k);
  const fused = rrf([bm25.search(query, 50), dense], { limit: mode === 'hybrid-rerank' ? 20 : k });
  if (mode === 'hybrid') return fused;
  return (await rerank(query, fused.map((r) => byId.get(r.id)))).slice(0, k);
}

// ── ask ──────────────────────────────────────────────────────────────────────
function highlightTerms(text, query) {
  const q = new Set(tokenize(query));
  return esc(text).replace(/[A-Za-z0-9][A-Za-z0-9'-]*/g, (w) => (q.has(tokenize(w)[0]) ? `<mark>${w}</mark>` : w));
}
$('#askForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const query = $('#q').value.trim();
  if (!query) return;
  if (!chunks.length) { setStatus('Add documents first (Library tab), or load the sample notes.'); return; }
  const btn = e.submitter || $('#askForm .btn');
  btn.disabled = true;
  setStatus('Searching…');
  try {
    const t0 = performance.now();
    const ranked = await retrieve(query, $('#mode').value, 5);
    const ms = Math.round(performance.now() - t0);
    const top = ranked.map((r) => ({ ...byId.get(r.id), score: r.score }));
    let semantic = null;
    if ($('#mode').value !== 'bm25') {
      // score candidate answer sentences from the best passages by meaning, not just shared words
      const sents = [...new Set(top.slice(0, 3).flatMap((c) => answerUnits(c.text, 2).map((u) => u.text)))];
      if ($('#mode').value === 'hybrid-rerank') {
        // the cross-encoder judges "does this answer the question", not just "same topic"
        const scored = await rerank(query, sents.map((s) => ({ id: s, text: s })));
        semantic = new Map(scored.map((r) => [r.id, r.score]));
      } else {
        const [[qv], vs] = await Promise.all([embed([QUERY_PREFIX + query]), embed(sents)]);
        semantic = new Map(sents.map((s, i) => [s, vs[i].reduce((a, x, j) => a + x * qv[j], 0)]));
      }
    }
    const ans = extractAnswer(query, top, bm25, { semantic, window: 2, maxSentences: 2 });
    // reader: a SQuAD-trained model extracts the exact answer span from the best passages
    let span = null;
    if ($('#useReader').checked) {
      const qa = await getReader();
      const readings = [];
      for (const c of top.slice(0, 2)) { const r = await qa(query, c.text); readings.push({ ...r, chunk: c }); }
      span = bestSpan(readings);
    }
    $('#answer').hidden = false;
    $('#timing').textContent = `${$('#mode').selectedOptions[0].text} · ${ms} ms`;
    const n = span ? top.indexOf(span.chunk) + 1 : 0;
    // show the answer sentence with the two that follow it, which usually carry the explanation
    let spanCtx = '';
    if (span) {
      const ss = sentencesOf(span.chunk.text), i = Math.max(0, ss.indexOf(span.sentence));
      spanCtx = ss.slice(i, i + 3).join(' ');
    }
    const evidence = ans.filter((a) => !spanCtx || !a.sentence.split(/(?<=[.!?])\s+/).some((x) => spanCtx.includes(x)));
    const spanHtml = span ? `<p class="span">${esc(span.answer)}</p><p class="ctx">${esc(spanCtx).replace(esc(span.answer), `<mark>${esc(span.answer)}</mark>`)}<sup><a href="#src${n}">[${n}]</a></sup> <small>reader confidence ${(span.score * 100).toFixed(0)}%</small></p>${evidence.length ? '<h3>Supporting evidence</h3>' : ''}` : '';
    $('#answerText').innerHTML = (spanHtml + (evidence.length
      ? evidence.map((a) => `<p>${esc(a.sentence)}<sup><a href="#src${a.cite.n}">[${a.cite.n}]</a></sup></p>`).join('')
      : '')) || '<p class="none">No passage in your documents answers this directly. Try rephrasing, or check the sources below.</p>';
    $('#sources').innerHTML = top.map((c, i) => `<li id="src${i + 1}"><div class="src-h"><b>[${i + 1}]</b>${esc(c.title)} · ${esc(c.label)}<span class="sc">score ${c.score.toFixed(3)}</span></div><p>${highlightTerms(c.text, query)}</p></li>`).join('');
    setStatus(`Retrieved ${top.length} passages from ${chunks.length} chunks on-device.`);
  } catch (err) { setStatus('⚠ ' + err.message); }
  finally { btn.disabled = false; }
});
$('#answerText').addEventListener('click', (e) => {
  const a = e.target.closest('a[href^="#src"]'); if (!a) return;
  e.preventDefault();
  const li = $(a.getAttribute('href')); li.scrollIntoView({ behavior: 'smooth', block: 'center' });
  li.classList.add('flash'); setTimeout(() => li.classList.remove('flash'), 1200);
});

// ── library ──────────────────────────────────────────────────────────────────
async function loadPdfjs() {
  const pdfjs = await import(PDFJS);
  // Workers can't be constructed from another origin; a same-origin blob that imports the CDN module works.
  pdfjs.GlobalWorkerOptions.workerSrc = URL.createObjectURL(new Blob([`import '${PDF_WORKER}';`], { type: 'text/javascript' }));
  return pdfjs;
}
async function parseFile(file) {
  const title = file.name.replace(/\.[^.]+$/, '');
  const base = { docId: `${file.name}-${file.size}`, title, bytes: file.size, addedAt: Date.now() };
  if (/\.pdf$/i.test(file.name) || file.type === 'application/pdf') {
    const pdfjs = await loadPdfjs();
    const pdf = await pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) }).promise;
    const pages = [];
    for (let p = 1; p <= pdf.numPages; p++) {
      const content = await (await pdf.getPage(p)).getTextContent();
      pages.push(content.items.map((it) => it.str + (it.hasEOL ? ' ' : '')).join('').replace(/\s+/g, ' ').trim());
      $('#progLabel').textContent = `Reading ${file.name}: page ${p} / ${pdf.numPages}`;
    }
    return { ...base, kind: 'pdf', pages };
  }
  const text = await file.text();
  if (/\.md$/i.test(file.name)) return { ...base, kind: 'md', ...markdownToPages(text) };
  return { ...base, kind: 'txt', pages: text.split(/\f|\n{3,}/).map((t) => t.replace(/\s+/g, ' ').trim()).filter(Boolean) };
}
async function addFiles(files) {
  $('#indexing').hidden = false;
  for (const f of files) {
    try {
      const doc = await parseFile(f);
      if (!doc.pages.some((p) => p.trim())) { setStatus(`⚠ ${f.name}: no extractable text (scanned PDF?)`); continue; }
      await db.saveDoc(doc);
      docs = docs.filter((d) => d.docId !== doc.docId).concat(doc);
    } catch (err) { setStatus(`⚠ ${f.name}: ${err.message}`); }
  }
  await rebuild();
}
$('#files').addEventListener('change', (e) => { addFiles([...e.target.files]); e.target.value = ''; });
const drop = $('#drop');
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); addFiles([...e.dataTransfer.files]); });
$('#loadSamples').addEventListener('click', async () => {
  const files = await Promise.all(SAMPLES.map(async (n) => new File([await (await fetch(`samples/${n}.md`)).text()], `${n}.md`, { type: 'text/markdown' })));
  await addFiles(files);
  showExamples();
});
$('#strategy').addEventListener('change', rebuild);
$('#size').addEventListener('change', rebuild);
$('#docs').addEventListener('click', async (e) => {
  const b = e.target.closest('[data-del]'); if (!b) return;
  await db.deleteDoc(b.dataset.del);
  docs = docs.filter((d) => d.docId !== b.dataset.del);
  await rebuild();
});
function renderLibrary() {
  $('#docCount').textContent = docs.length;
  const per = new Map(); chunks.forEach((c) => per.set(c.docId, (per.get(c.docId) || 0) + 1));
  $('#docs').innerHTML = docs.map((d) => `<li>${d.kind === 'pdf' ? '📄' : '📝'} <span>${esc(d.title)}<br><small>${d.pages.length} ${d.kind === 'md' ? 'sections' : 'pages'} · ${per.get(d.docId) || 0} chunks · ${(d.bytes / 1024).toFixed(0)} KB</small></span><button data-del="${esc(d.docId)}" aria-label="Remove ${esc(d.title)}">✕</button></li>`).join('') || '<li><small>No documents yet.</small></li>';
  $('#libStats').textContent = chunks.length ? `${chunks.length} chunks · ${settings().strategy} ${settings().size}w` : '';
}
async function showExamples() {
  if (!docs.some((d) => SAMPLES.includes(d.title))) { $('#examples').innerHTML = ''; return; }
  const qs = await (await fetch('samples/queries.json')).json();
  $('#examples').innerHTML = [0, 5, 11, 17].map((i) => `<button type="button">${esc(qs[i].question)}</button>`).join('');
}
$('#examples').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { $('#q').value = b.textContent; $('#askForm').requestSubmit(); } });

// ── evaluation ───────────────────────────────────────────────────────────────
async function runEval(queries, title) {
  if (!queries.length) { setStatus('No evaluation queries available for the current documents.'); return; }
  $('#evalProg').hidden = false;
  $('#eProg').max = queries.length * MODES.length; $('#eProg').value = 0;
  const results = [];
  for (const [mode, label] of MODES) {
    const runs = [];
    let ms = 0;
    for (const q of queries) {
      const t0 = performance.now();
      const ranked = await retrieve(q.query, mode, 10);
      ms += performance.now() - t0;
      runs.push({ ranked: ranked.map((r) => r.id), relevant: q.relevant, query: q.query });
      $('#eProg').value++;
      $('#eLabel').textContent = `${label}: ${runs.length} / ${queries.length}`;
      await tick();
    }
    results.push({ mode, label, metrics: evaluate(runs, 10), ms: ms / queries.length, runs });
  }
  $('#evalProg').hidden = true;
  const best = results.reduce((a, b) => (b.metrics.mrr > a.metrics.mrr ? b : a));
  const pct = (v) => `<span class="bar" style="width:${Math.round(v * 60)}px"></span>${(v * 100).toFixed(0)}%`;
  $('#evalOut').hidden = false;
  $('#evalTitle').textContent = `${title} · ${queries.length} queries · ${chunks.length} chunks`;
  $('#evalRows').innerHTML = results.map((r) => `<tr class="${r === best ? 'best' : ''}"><td>${r.label}</td><td>${pct(r.metrics.recall1)}</td><td>${pct(r.metrics.recall5)}</td><td>${pct(r.metrics.recall10)}</td><td>${r.metrics.mrr.toFixed(3)}</td><td>${r.metrics.ndcg.toFixed(3)}</td><td>${r.ms.toFixed(0)}</td></tr>`).join('');
  const misses = best.runs.filter((r) => r.ranked[0] !== r.relevant).slice(0, 8);
  $('#misses').innerHTML = misses.map((r) => { const exp = byId.get(r.relevant), got = byId.get(r.ranked[0]); return `<li>“${esc(r.query)}”: expected <b>${esc(exp.title)} · ${esc(exp.label)}</b>, top hit ${got ? `${esc(got.title)} · ${esc(got.label)}` : 'none'}</li>`; }).join('') || '<li>None. Every query ranked its source first.</li>';
  window.__scholarEval = results.map((r) => ({ mode: r.mode, ...r.metrics, ms: Math.round(r.ms) }));
}
$('#evalSyn').addEventListener('click', () => runEval(syntheticQueries(chunks, { n: 40, seed: 7 }), 'Synthetic keyword queries'));
$('#evalLab').addEventListener('click', async () => {
  const qs = await (await fetch('samples/queries.json')).json();
  runEval(resolveLabeled(qs, chunks.filter((c) => SAMPLES.includes(c.docId.replace(/\.md-\d+$/, '')))), 'Paraphrased questions');
});

// ── tabs & boot ──────────────────────────────────────────────────────────────
function setStatus(t) { $('#status').textContent = t; }
document.querySelector('.tabs').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-tab]'); if (!b) return;
  document.querySelectorAll('.tabs button').forEach((x) => x.classList.toggle('on', x === b));
  for (const t of ['ask', 'library', 'eval']) $(`#tab-${t}`).hidden = t !== b.dataset.tab;
});
(async () => {
  try { docs = await db.allDocs(); } catch { docs = []; }
  if (docs.length) { setStatus('Loading index…'); await rebuild(); showExamples(); }
  else renderLibrary();
})();

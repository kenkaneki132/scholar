// Tiny IndexedDB wrapper: documents and cached embeddings persist across visits.
const DB = 'scholar', VERSION = 1;

function open() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      db.createObjectStore('docs', { keyPath: 'docId' });
      db.createObjectStore('vectors');          // key: `${model}|${settings}|${chunkId}` → Float32Array
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

let dbp;
const db = () => (dbp ??= open());
const tx = async (store, mode, fn) => {
  const d = await db();
  return new Promise((resolve, reject) => {
    const t = d.transaction(store, mode);
    const out = fn(t.objectStore(store));
    // a missing key yields request.result === undefined; never hand back the request object itself
    t.oncomplete = () => resolve(out instanceof IDBRequest ? out.result : out);
    t.onerror = () => reject(t.error);
  });
};

export const saveDoc = (doc) => tx('docs', 'readwrite', (s) => s.put(doc));
export const deleteDoc = (docId) => tx('docs', 'readwrite', (s) => s.delete(docId));
export const allDocs = () => tx('docs', 'readonly', (s) => s.getAll());
export const getVector = (key) => tx('vectors', 'readonly', (s) => s.get(key));
export const putVectors = (entries) => tx('vectors', 'readwrite', (s) => { for (const [k, v] of entries) s.put(v, k); });
export const clearVectors = () => tx('vectors', 'readwrite', (s) => s.clear());

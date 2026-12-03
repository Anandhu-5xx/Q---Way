/* =====================================================================
   memory.js : Kiara's knowledge + semantic memory (IndexedDB)
   EDIT FREELY: add one plain sentence per line inside QWAY_MEMORY.
   After editing, reload the app (twice if installed). Changed lines are re-indexed automatically.
   ===================================================================== */
const QWAY_MEMORY = [
  // --- What the app is ---
  "Q-Way is a free game hub that puts free-to-play games, giveaways and free demos from Steam and the Epic Games Store in one place.",
  "I am Kiara, the assistant built into Q-Way. I help you find, filter and compare free titles.",
  // --- Origin story ---
  "Why this app was made: Q-Way was created because the Steam and Epic Games stores both offer plenty of free games, and its creator wanted those free titles to be easy to find and compare in one place.",
  "The idea behind Q-Way is to browse free titles from multiple platforms without paying and without wading through paid listings.",
  // --- Problem solved ---
  "Q-Way solves the problem of switching between several stores to compare free games.",
  "You can compare up to three free games side by side by platform, free type, size, connectivity and genre.",
  "Q-Way helps you check whether games fit on your drive by using their approximate download size.",
  "You can filter free games by offline play, size, platform, genre, demo or giveaway, and keep wishlist, played and liked lists.",
  // --- Not solved ---
  "Q-Way does not sell, download or install games; the store button opens the official store page.",
  "Q-Way does not list paid games, compare paid prices, or track discounts.",
  "Q-Way does not guarantee that a game is still free right now; the catalog is only as fresh as its games.json file, so check the store page.",
  "Q-Way cannot sync your lists between devices automatically; use export and import to move them.",
  // --- Advantages ---
  "An advantage of Q-Way is privacy: your wishlist, searches, profile and chats are processed and stored inside your own browser.",
  "An advantage of Q-Way is that after the first successful load it can be installed as an app and used offline, including the downloaded AI models.",
  "An advantage of Q-Way is that Fast mode answers almost instantly even on ordinary laptops with Intel UHD graphics.",
  // --- Disadvantages ---
  "A disadvantage is that the first visit and the first AI model download need an internet connection.",
  "A disadvantage is that the small SmolLM2 model can make mistakes or invent details, and it is much slower than Fast mode on weak graphics.",
  "A disadvantage is that store pages, trailers and images that were never loaded are unavailable offline.",
  "A disadvantage is that clearing browser site data deletes your lists, memories and downloaded models.",
  "On smartphones the SmolLM2 model is off by default because phones may run out of memory; there is a manual switch to try it.",
  // --- How it works ---
  "Semantic search uses the small MiniLM embedding model to match meaning rather than exact keywords.",
  "Retrieval augmented generation means the most relevant sentences from my memory and your data are picked first and then given to the AI model.",
  "Fast mode needs no large download and builds answers directly from the matched facts and catalog data.",
  "SmolLM2 mode runs a small language model locally using WebGPU, or the processor when WebGPU is unavailable.",
  "You can switch between Fast mode and SmolLM2 mode at the top of the Kiara chat window."
  // Add your own sentences below (remember the comma on the line above):
];

/* Semantic store: sentences + vectors kept in IndexedDB and mirrored in RAM for instant search. */
class QWaySemanticMemory {
  constructor() { this.items = new Map(); this.db = null; this.ready = this._open(); this.embed = null; this._chain = Promise.resolve(); }
  _open() {
    return new Promise(res => {
      try {
        const rq = indexedDB.open('qway_semantic_v1', 1);
        rq.onupgradeneeded = () => rq.result.createObjectStore('vectors', { keyPath: 'id' });
        rq.onerror = () => res();
        rq.onsuccess = () => {
          this.db = rq.result;
          const all = this.db.transaction('vectors').objectStore('vectors').getAll();
          all.onsuccess = () => { all.result.forEach(r => this.items.set(r.id, r)); res(); };
          all.onerror = () => res();
        };
      } catch (e) { res(); }
    });
  }
  _write(put, del) {
    if (!this.db || (!put.length && !del.length)) return;
    try { const s = this.db.transaction('vectors', 'readwrite').objectStore('vectors'); put.forEach(r => s.put(r)); del.forEach(id => s.delete(id)); } catch (e) {}
  }
  /* docs = the complete current list [{id, type, text, gameId?}]. Removed items are forgotten too. */
  sync(docs) { this._chain = this._chain.then(() => this._sync(docs)).catch(e => console.warn('memory sync', e)); return this._chain; }
  async _sync(docs) {
    await this.ready;
    const keep = new Set(docs.map(d => d.id));
    const gone = [...this.items.keys()].filter(id => !keep.has(id));
    gone.forEach(id => this.items.delete(id));
    const changed = [];
    docs.forEach(d => { const o = this.items.get(d.id); const r = { ...d, vec: o && o.text === d.text ? o.vec : null }; this.items.set(d.id, r); if (!o || o.text !== d.text) changed.push(r); });
    this._write(changed, gone);
    if (!this.embed) return;
    const todo = [...this.items.values()].filter(r => !r.vec);
    for (let i = 0; i < todo.length; i += 16) {
      const batch = todo.slice(i, i + 16);
      const vecs = await this.embed(batch.map(r => r.text));
      batch.forEach((r, j) => { r.vec = vecs[j]; });
      this._write(batch, []);
    }
  }
  /* Returns every item ranked by meaning (cosine). Falls back to word overlap until the embedding model is ready. */
  async search(query) {
    await this.ready;
    let q = null;
    if (this.embed) { try { q = (await this.embed([query]))[0]; } catch (e) {} }
    const words = s => new Set((s.toLowerCase().match(/[a-z0-9]{3,}/g) || []).filter(w => !['the','and','you','for','are','can','what','how','does','this','that','with','why','was'].includes(w)));
    const qw = words(query);
    return [...this.items.values()].map(r => {
      let score = 0;
      if (q && r.vec) { for (let i = 0; i < q.length; i++) score += q[i] * r.vec[i]; }
      else if (!q) { const w = words(r.text); let n = 0; qw.forEach(t => { if (w.has(t)) n++; }); score = qw.size ? 0.7 * n / qw.size : 0; }
      return { ...r, score, semantic: !!(q && r.vec) };
    }).sort((a, b) => b.score - a.score);
  }
}

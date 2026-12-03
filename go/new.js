/* new.js : (1) AI engine when run as a Web Worker, (2) app upgrade layer when run in the page. */
if (typeof window === 'undefined') {
  /* ---------------- WORKER ---------------- */
  const LIBS = ['https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1', 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1'];
  let lib, extractor, generator, tokenizerRef, stopper, device = '', loading = null;
  async function getLib() {
    if (lib) return lib;
    let last;
    for (const u of LIBS) {
      try { lib = await import(u); break; } catch (e) { last = e; }
    }
    if (!lib) throw last;
    lib.env.allowLocalModels = false;
    lib.env.useBrowserCache = true;
    if ('useWasmCache' in lib.env) lib.env.useWasmCache = true;
    return lib;
  }
  function progress(tag) {
    const files = {}; let t0 = 0;
    return p => {
      if (p.status !== 'progress' || !p.total) return;
      files[p.file] = [p.loaded, p.total];
      if (Date.now() - t0 < 200) return;
      t0 = Date.now();
      let a = 0, b = 0; Object.values(files).forEach(f => { a += f[0]; b += f[1]; });
      postMessage({ type: 'PROGRESS', tag, pct: Math.round(a / b * 100), mb: Math.round(a / 1048576), total: Math.round(b / 1048576) });
    };
  }
  async function loadEmbed() {
    const L = await getLib();
    if (!extractor) extractor = await L.pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', { device: 'wasm', dtype: 'q8', progress_callback: progress('embed') });
  }
  async function loadLLM(modelId) {
    const L = await getLib();
    const tries = [];
    try {
      const ad = self.navigator.gpu && await self.navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (ad) {
        if (ad.features.has('shader-f16')) tries.push(['webgpu', 'q4f16']);
        tries.push(['webgpu', 'q4']);
      }
    } catch (e) {}
    tries.push(['wasm', 'q4']);
    let last;
    for (const [dev, dtype] of tries) {
      try {
        const g = await L.pipeline('text-generation', modelId, { device: dev, dtype, progress_callback: progress('llm') });
        postMessage({ type: 'PROGRESS', tag: 'llm', text: 'Warming up…' });
        await g('Hi', { max_new_tokens: 1 });   // compiles shaders now, so the first real answer starts quickly
        generator = g; tokenizerRef = g.tokenizer; device = dev + ' / ' + dtype;
        return;
      } catch (e) { last = e; }
    }
    throw last;
  }
  self.onmessage = async ({ data }) => {
    const { type, id } = data;
    try {
      if (type === 'EMBED') {
        loading = loading || loadEmbed().catch(e => { loading = null; throw e; });
        await loading;
        const out = await extractor(data.texts, { pooling: 'mean', normalize: true });
        postMessage({ type: 'VECTORS', id, vectors: out.tolist() });
      } else if (type === 'LOAD') {
        await loadLLM(data.modelId);
        postMessage({ type: 'LOADED', modelId: data.modelId, device });
      } else if (type === 'GENERATE') {
        const L = await getLib();
        stopper = new L.InterruptableStoppingCriteria();
        let text = '';
        const streamer = new L.TextStreamer(tokenizerRef, { skip_prompt: true, skip_special_tokens: true,
          callback_function: t => { text += t; postMessage({ type: 'TOKEN', id, text }); } });
        await generator(data.messages, { max_new_tokens: 110, do_sample: false, repetition_penalty: 1.15, streamer, stopping_criteria: stopper });
        postMessage({ type: 'RESULT', id, text });
      } else if (type === 'STOP') { stopper && stopper.interrupt(); }
    } catch (e) {
      postMessage({ type: 'ERROR', id, stage: type, error: String(e && e.message || e) });
    }
  };
} else {
  /* ---------------- PAGE ---------------- */
  const W = window;
  const $ = id => document.getElementById(id);
  const isPhone = (navigator.userAgentData && navigator.userAgentData.mobile) || /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));
  const phoneAllowed = () => !isPhone || safeStorageGet('qway_phone_ai', 'false') === 'true';
  const memory = new QWaySemanticMemory();
  let liked = safeStorageGet('qway_liked', []);
  let profile = safeStorageGet('qway_profile', '');
  let wanted = safeStorageGet('qway_engine_mode', 'fast');
  let llmBusy = false, llmLoading = false, seq = 0;

  /* ----- semantic (MiniLM) worker ----- */
  let embedWorker = null; const waiting = new Map();
  function embedCall(texts) {
    return new Promise((res, rej) => { const id = ++seq; waiting.set(id, { res, rej }); embedWorker.postMessage({ type: 'EMBED', id, texts }); });
  }
  const semStatus = t => { const e = $('qway-semantic-status'); if (e) e.textContent = t; };
  let semanticStarting = false;
  W.qwayStartSemantic = async function () {
    if (semanticStarting || memory.embed) return;
    semanticStarting = true; semStatus('Semantic memory: loading small model (first time only)…');
    try {
      embedWorker = new Worker('./new.js');
      embedWorker.onmessage = ({ data }) => {
        if (data.type === 'PROGRESS') return semStatus(`Semantic memory: downloading ${data.pct || 0}%`);
        const p = waiting.get(data.id); if (!p) return; waiting.delete(data.id);
        data.type === 'VECTORS' ? p.res(data.vectors) : p.rej(new Error(data.error));
      };
      embedWorker.onerror = () => { waiting.forEach(p => p.rej(new Error('worker failed'))); waiting.clear(); };
      await embedCall(['warm up']);
      memory.embed = embedCall;
      semStatus('Semantic memory: indexing…');
      await refreshMemory();
      semStatus('Semantic memory: ready (meaning-based, offline)');
    } catch (e) {
      embedWorker && embedWorker.terminate(); embedWorker = null; semanticStarting = false;
      semStatus('Semantic memory: word matching for now (model needs one online load)');
    }
  };
  function buildDocs() {
    const d = [];
    QWAY_MEMORY.forEach((t, i) => d.push({ id: 'about_' + i, type: 'about', text: t }));
    String(profile).split('\n').map(s => s.trim()).filter(Boolean).forEach((t, i) => d.push({ id: 'profile_' + i, type: 'user', text: 'About the user: ' + t }));
    Object.entries(userMemories || {}).forEach(([k, v]) => d.push({ id: 'fact_' + k, type: 'user', text: `The user's ${k.replace(/_/g, ' ')} is ${v}.` }));
    [['wishlist', wishlist, 'wishlist'], ['played', downloaded, 'played games list'], ['liked', liked, 'liked games']].forEach(([k, list, label]) => {
      d.push({ id: 'list_' + k, type: 'user', text: list.length ? `The user's ${label}: ${list.map(g => g.title).join(', ')}.` : `The user's ${label} is empty.` });
    });
    if (searchHistory.length) d.push({ id: 'searches', type: 'user', text: 'The user recently searched for: ' + searchHistory.slice(0, 8).join('; ') + '.' });
    (gamesData || []).forEach(g => d.push({ id: 'game_' + g.id, type: 'game', gameId: g.id, text: `${g.title}: ${g.genre} ${g.freeType === 'f2p' ? 'free to play' : g.freeType} game on ${g.platform}, ${g.playMode}, about ${g.approxSize}. ${g.features} Similar to ${g.similarTo}.` }));
    return d;
  }
  let refreshTimer = null;
  function refreshMemory() { return memory.sync(buildDocs()); }
  const refreshSoon = () => { clearTimeout(refreshTimer); refreshTimer = setTimeout(refreshMemory, 250); };

  /* ----- game ranking by meaning ----- */
  let sem = { q: '', map: new Map() };
  W.qwayPrepareSemantic = async function (q) {
    const hits = await memory.search(q);
    sem = { q, map: new Map(hits.filter(h => h.type === 'game' && h.semantic).map(h => [h.gameId, Math.max(0, h.score)])) };
  };
  const baseVector = W.extractHybridFeatureVector;
  W.extractHybridFeatureVector = function (game, intent) {
    const v = baseVector(game, intent);
    if (intent && intent.rawQuery === sem.q && sem.map.has(game.id)) v[7] = Math.min(1, 0.25 * v[7] + 1.4 * sem.map.get(game.id));
    return v;
  };
  W.qwaySemanticIds = new Set();
  W.qwayLiveSearch = async function (q) {
    if (!memory.embed || q.length < 3) { W.qwaySemanticIds = new Set(); return; }
    const hits = (await memory.search(q)).filter(h => h.type === 'game' && h.score > 0.3).slice(0, 8);
    if (q !== searchQuery) return;
    W.qwaySemanticIds = new Set(hits.map(h => h.gameId));
    if (!kiaraFilterState.active) renderGames();
  };

  /* ----- language model ----- */
  let llm = null; const jobs = new Map();
  const llmStatus = t => { const e = $('smollm-progress-text'); if (e) e.textContent = t; };
  const bar = p => { const e = $('qway-bar'); if (e) { e.style.width = p + '%'; e.parentElement.classList.toggle('hidden', p <= 0 || p >= 100); } };
  function paintMode() {
    const active = wanted === 'smollm2' && smollmLoaded ? 'smollm2' : 'fast';
    engineMode = active;
    const b = $('kiara-engine-badge'); if (b) b.textContent = active === 'smollm2' ? 'SmolLM2 (Local)' : (wanted === 'smollm2' && llmLoading ? 'Fast · AI loading' : 'Fast');
    ['fast', 'smollm2'].forEach(m => { const e = $('qway-mode-' + m); if (e) e.className = 'flex-1 py-1.5 rounded-lg font-bold ' + (wanted === m ? 'bg-neonCyan text-darkBg' : 'glass-card text-gray-400'); });
    const s = $('kiara-engine-mode-select'); if (s) s.value = wanted;
    $('unload-smollm-btn')?.classList.toggle('hidden', !smollmLoaded);
  }
  W.switchEngineMode = function (m) {
    wanted = m === 'smollm2' ? 'smollm2' : 'fast';
    if (wanted === 'smollm2' && !phoneAllowed()) { wanted = 'fast'; showToast('Turn on "AI model on this phone" in Kiara settings first.'); $('kiara-settings-drawer')?.classList.remove('hidden'); }
    safeStorageSet('qway_engine_mode', wanted);
    if (wanted === 'smollm2' && !smollmLoaded && !llmLoading) {
      if (safeStorageGet('qway_llm_ready', '') === $('smollm-model-select').value) downloadSmolLM2Model();
      else { showToast("Tap 'Download AI Model'. Fast mode answers meanwhile."); $('kiara-settings-drawer')?.classList.remove('hidden'); }
    }
    paintMode();
  };
  function killLLM(msg) {
    llm && llm.terminate(); llm = null; smollmLoaded = false; llmLoading = false; llmBusy = false;
    jobs.forEach(j => j.rej(new Error(msg))); jobs.clear(); bar(0);
    const b = $('download-smollm-btn'); if (b) { b.disabled = false; b.textContent = 'Download AI Model'; }
    llmStatus(msg); paintMode();
  }
  W.downloadSmolLM2Model = function () {
    if (!phoneAllowed()) return showToast('AI model is switched off on this phone.');
    if (llmLoading) return;
    smollmModelId = $('smollm-model-select').value; safeStorageSet('qway_smollm_model', smollmModelId);
    if (llm) killLLM('Reloading…');
    llmLoading = true; wanted = 'smollm2'; safeStorageSet('qway_engine_mode', wanted); requestPersistentStorage();
    const btn = $('download-smollm-btn'); btn.disabled = true; btn.textContent = 'Loading…'; llmStatus('Starting…'); paintMode();
    llm = new Worker('./new.js');
    llm.onerror = () => killLLM('AI engine could not start. Fast mode is still working.');
    llm.onmessage = ({ data }) => {
      if (data.type === 'PROGRESS') { if (data.text) llmStatus(data.text); else { bar(data.pct); llmStatus(`Loading ${data.pct}% (${data.mb}/${data.total} MB)`); } }
      else if (data.type === 'LOADED') {
        smollmLoaded = true; llmLoading = false; bar(0); btn.textContent = 'Loaded ✓'; safeStorageSet('qway_llm_ready', data.modelId);
        llmStatus(`Ready on ${data.device}. Saved for offline use.`); paintMode(); showToast('SmolLM2 is ready.');
      } else if (data.type === 'ERROR' && data.stage === 'LOAD') killLLM('Load failed: ' + data.error.slice(0, 120) + '. Check internet and retry.');
      else { const j = jobs.get(data.id); if (!j) return;
        if (data.type === 'TOKEN') j.token(data.text); else { jobs.delete(data.id); data.type === 'RESULT' ? j.res(data.text) : j.rej(new Error(data.error)); } }
    };
    llm.postMessage({ type: 'LOAD', modelId: smollmModelId });
  };
  W.unloadSmolLM2Model = function () { wanted = 'fast'; safeStorageSet('qway_engine_mode', wanted); killLLM('Unloaded. The download stays cached.'); };

  /* Streams a SmolLM2 answer into a new bubble, grounded on the retrieved sentences. */
  W.qwayStreamAnswer = async function (question, facts) {
    if (!(wanted === 'smollm2' && smollmLoaded) || llmBusy) return;
    llmBusy = true; const id = ++seq;
    const box = $('kiara-messages'); const w = document.createElement('div'); w.className = 'flex items-start gap-2.5';
    w.innerHTML = `${renderKiaraAvatarMini()}<div class="flex-1 glass-card p-3 rounded-2xl text-xs border border-purple-400/25"><div class="text-[10px] text-neonCyan font-mono mb-1">SmolLM2 · local · may be wrong <button type="button" class="underline ml-2">Stop</button></div><p class="leading-relaxed whitespace-pre-wrap">Thinking…</p></div>`;
    box.appendChild(w); box.scrollTop = box.scrollHeight;
    const p = w.querySelector('p'), stop = w.querySelector('button'); stop.onclick = () => llm && llm.postMessage({ type: 'STOP' });
    try {
      await new Promise((res, rej) => {
        jobs.set(id, { res, rej, token: t => { p.textContent = t; box.scrollTop = box.scrollHeight; } });
        llm.postMessage({ type: 'GENERATE', id, messages: [
          { role: 'system', content: 'Your name is Kiara. You are the assistant inside Q-Way, an app that only lists free games from Steam and Epic Games. The person chatting is not you. Reply in at most two short sentences. Do not invent features or facts. If unsure, say you do not know.\nFacts:\n- ' + facts.join('\n- ') },
          { role: 'user', content: question }] });
      });
    } catch (e) { p.textContent = 'The AI model could not finish. The Fast answer above still applies.'; }
    stop.remove(); llmBusy = false;
  };
  W.qwayFactsFor = async function (q, matches) {
    const hits = (await memory.search(q)).filter(h => h.type !== 'game' && h.score > 0.15).slice(0, 3).map(h => h.text);
    return [...(matches || []).slice(0, 4).map(m => `${m.game.title}: ${m.game.freeType}, ${m.game.platform}, ${m.game.approxSize}, ${m.game.playMode}.`), ...hits].slice(0, 7);
  };
  /* ----- conversation router: checked answers first, the small AI model only for open questions ----- */
  const GENRES = /\b(shooter|fps|rpg|mmorpg|moba|anime|survival|action|adventure|open world|sci-?fi|racing|strategy|puzzle|horror|sports|fighting|platformer|simulation|offline|online|co-?op)\b/i;
  const baseExtract = W.extractAndSaveMemories;
  function dropBadMemories() {
    let bad = false;
    if (userMemories.favorite_genre && !GENRES.test(userMemories.favorite_genre)) { delete userMemories.favorite_genre; bad = true; }
    if (userMemories.user_name && /^(kiara|you)$/i.test(userMemories.user_name)) { delete userMemories.user_name; bad = true; }
    if (bad) { safeStorageSet('qway_kiara_memories_v1', userMemories); renderSavedMemoriesUI(); }
  }
  W.extractAndSaveMemories = function (t) { const r = baseExtract(t); dropBadMemories(); return r.filter(x => { const k = x.split(':')[0].replace(/ /g, '_'); return k in userMemories; }); };
  function userName() {
    if (userMemories.user_name) return userMemories.user_name;
    const m = String(profile).match(/\b(?:i am|i'm|my name is|call me)\s+([A-Z][\w-]+|[a-z][\w-]+)\s*(?:$|[.,\n])/im);
    return m ? m[1] : '';
  }
  const titles = l => l.map(g => g.title).join(', ');
  const A = {
    greet: () => `Hi${userName() ? ' ' + userName() : ''}! I'm Kiara. Ask me for free games, for example "offline games under 20 GB".`,
    meet: () => `Nice to meet you too${userName() ? ', ' + userName() : ''}! What would you like to play?`,
    howru: () => "I'm doing fine, thanks. Shall I find you a free game?",
    thanks: () => "You're welcome!",
    bye: () => 'Bye! Happy gaming.',
    like: () => "That's kind of you, thank you! If you tap 👍 on games you enjoy, my picks for you will get better.",
    who: () => "I'm Kiara, the assistant built into Q-Way. I help you find, filter and compare free games, giveaways and demos from Steam and the Epic Games Store.",
    me: () => userName() ? `You are ${userName()}.${profile ? ' Your profile says: ' + profile.replace(/\n+/g, '; ') : ''}` : "I don't know your name yet. Say \"my name is …\" or add it to your profile.",
    free: () => 'Yes. Q-Way is free to use and lists only free-to-play games, giveaways and free demos. It sells nothing. Some free-to-play games offer optional in-game purchases, and giveaways can end, so check the store page.',
    what: () => 'Q-Way is a free game hub. It puts free-to-play games, giveaways and demos from Steam and the Epic Games Store in one place so you can filter and compare them. It does not sell or download games; the store button opens the official page.',
    why: () => 'Q-Way was made because Steam and the Epic Games Store both have plenty of free games, and its creator wanted them easy to find and compare in one place, without wading through paid listings.',
    pros: () => 'Advantages: free titles from two stores in one place, side-by-side comparison, size and offline filters, your data stays in your browser, and it works offline after the first load.',
    cons: () => 'Disadvantages: the first load and model download need internet, the catalog may be out of date, the small AI model can make mistakes, and clearing browser data removes your lists.',
    cannot: () => 'Q-Way does not sell, download or install games, does not list paid games or discounts, cannot guarantee a title is still free, and does not sync between devices.',
    searches: () => searchHistory.length ? 'Your recent searches: ' + searchHistory.slice(0, 6).join('; ') + '.' : 'You have no saved searches.',
    lists: () => `Wishlist: ${titles(wishlist) || 'empty'}. Played: ${titles(downloaded) || 'empty'}. Liked: ${titles(liked) || 'empty'}.`
  };
  const RULES = [
    ['greet', /^(hi+|he+y+|hel+o+|hai|yo|namaste|good (morning|afternoon|evening))( there)?( kiara)?[\s!.?]*$/],
    ['meet', /\bnice (to )?me+t/], ['howru', /\bhow (are|r) (you|u)\b/],
    ['thanks', /^(thanks|thank you|thx)\b/], ['bye', /^(bye|good ?bye|see you|good night)\b/],
    ['like', /\bi (really )?(like|love) (you|u|kiara)\b/],
    ['who', /\b(who|what) (are|r) (you|u)\b|\bwho is kiara\b|\byour name\b|\bintroduce yourself\b/],
    ['me', /\bwho am i\b|\bmy name\??$|\bwhat do you know about me\b/],
    ['free', /\b(is|are) (it|this|q.?way|the (app|platform|site))( really| actually| all)? free\b|\bdo i (have to |need to )?pay\b/],
    ['cannot', /\b(not|n't|cannot) (it )?(solve|do)\b|\blimitations?\b/], ['cons', /\bdisadvantages?\b|\bdrawbacks?\b/], ['pros', /\badvantages?\b|\bbenefits?\b/],
    ['why', /\bwhy\b.*\b(app|platform|q.?way|this)\b.*\b(made|created|built|here|exist)|\bwhy (was|did).*(made|create|build)|\bwhat problem\b/],
    ['what', /\bwhat\b.*\b(is|about)\b.*\b(q.?way|this (app|platform|site|website))\b|\bwhat is this( actually)?\??$/],
    ['searches', /\bmy (recent )?search(es| history)\b|\bwhat did i search\b/], ['lists', /\bwhat('s| is| are)? (in )?my (wishlist|liked|played)/]
  ];
  const EXAMPLES = { who: 'tell me who you are', what: 'explain what this application is', why: 'what is the reason this app was created', free: 'does using this cost money', pros: 'what is good about this app', cons: 'what are the weak points of this app', cannot: 'what is this app unable to do' };
  const exampleVecs = {};
  async function meaningIntent(q) {
    if (!memory.embed) return null;
    const keys = Object.keys(EXAMPLES);
    if (!exampleVecs.who) (await memory.embed(keys.map(k => EXAMPLES[k]))).forEach((v, i) => { exampleVecs[keys[i]] = v; });
    const v = (await memory.embed([q]))[0];
    const best = keys.map(k => [k, exampleVecs[k].reduce((s, x, i) => s + x * v[i], 0)]).sort((a, b) => b[1] - a[1])[0];
    return best[1] > 0.6 ? best[0] : null;
  }
  const say = t => appendKiaraResponseBubble(escapeHtml(t), []);
  async function showTaste() {
    const loved = [...liked, ...wishlist, ...downloaded];
    const stated = [userMemories.favorite_genre, userMemories.preferred_mode, ...String(profile).split('\n').filter(l => GENRES.test(l))].filter(Boolean);
    if (!loved.length && !stated.length) return say("I don't know your taste yet. Tap 👍 or ♥ on a few games, or add a line such as \"I enjoy offline RPGs\" to your profile, then ask again.");
    const taste = [...stated, ...loved.map(g => `${g.genre} ${g.features} ${g.playMode}`)].join('. ').slice(0, 900);
    const seen = new Set(loved.map(g => g.id));
    const hits = (await memory.search(taste)).filter(h => h.type === 'game' && !seen.has(h.gameId)).slice(0, 4);
    const matches = hits.map(h => ({ game: gamesData.find(g => g.id === h.gameId), score: h.score })).filter(m => m.game).map(m => ({ ...m, why: m.game.genre }));
    if (!matches.length) return say("I couldn't find a new match for your taste in this catalog.");
    appendKiaraResponseBubble(escapeHtml(`Based on ${loved.length ? titles(loved.slice(0, 3)) : stated.join(', ')}, try these:`), matches);
  }
  W.qwayTryKnowledgeAnswer = async function (q, intent, learned) {
    if (!['self_or_ml_query', 'conversational_nlp', 'search', 'recommend'].includes(intent.action)) return false;
    const l = q.toLowerCase().trim();
    const rule = RULES.find(r => r[1].test(l));
    if (rule) { say(A[rule[0]]()); return true; }
    if (/\b(my taste|for me|i would like|i might like|suit me)\b/.test(l)) { await showTaste(); return true; }
    if (learned.length) { say(`Got it. I'll remember: ${learned.join(', ')}.`); return true; }
    const gameAsk = /\b(games?|demos?|giveaways?|\d+\s*gb|offline|online|under|below|steam|epic|shooter|fps|rpg|anime|survival|open world|action|adventure|recommend|compare|play)\b/.test(l)
      || gamesData.some(g => l.includes(g.title.toLowerCase()));
    if (gameAsk) return false;
    const k = await meaningIntent(q);
    if (k) { say(A[k]()); return true; }
    const hits = (await memory.search(q)).filter(h => h.type === 'about');
    const top = hits[0];
    if (top && top.score > (top.semantic ? 0.5 : 0.45)) { say(top.text.replace(/^Why this app was made: /, '')); return true; }
    if (wanted === 'smollm2' && smollmLoaded && !llmBusy) {
      const facts = [A.who(), A.what()]; if (userName()) facts.push(`The person chatting with you is called ${userName()}. That is their name, not yours.`);
      await qwayStreamAnswer(q, facts); return true;
    }
    say("I'm not sure about that. I can help with free games, your lists, and questions about Q-Way.");
    return true;
  };

  /* ----- avatar ----- */
  const avatar = cls => `<span class="${cls} relative overflow-hidden rounded-full bg-gradient-to-br from-neonCyan to-neonPurple text-darkBg font-black flex items-center justify-center shrink-0">K<img src="./kiara.png" alt="Kiara" class="absolute inset-0 w-full h-full object-cover" onerror="this.remove()"></span>`;
  W.renderKiaraAvatarMini = () => avatar('w-7 h-7 text-xs');

  /* ----- likes + profile ----- */
  W.qwayIsLiked = id => liked.some(g => g.id === id);
  W.toggleLike = function (id) {
    const g = gamesData.find(x => x.id === id); if (!g) return;
    const i = liked.findIndex(x => x.id === id); i > -1 ? liked.splice(i, 1) : liked.push(g);
    safeStorageSet('qway_liked', liked); renderGames(); refreshSoon(); showToast(i > -1 ? 'Removed like' : `Liked "${g.title}"`);
  };
  W.qwaySaveProfile = function () { profile = $('qway-profile').value.slice(0, 3000); safeStorageSet('qway_profile', profile); refreshMemory(); showToast('Profile saved. Kiara knows it now.'); };
  ['updateSidebarCounts', 'recordSearchHistory', 'extractAndSaveMemories', 'deleteUserMemory', 'clearSearchHistory', 'removeSearchHistoryItem', 'onCatalogLoaded'].forEach(n => {
    const f = W[n]; W[n] = function (...a) { const r = f.apply(this, a); refreshSoon(); return r; };
  });

  nlpLearner.synthesizeClauseFromSeed = () => ''; // the old Markov filler produced broken sentences

  /* ----- PWA ----- */
  function setManifest(img) {
    const icon = size => { const c = document.createElement('canvas'); c.width = c.height = size; const x = c.getContext('2d');
      x.fillStyle = '#05070a'; x.fillRect(0, 0, size, size);
      if (img) { const s = Math.min(img.width, img.height); x.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, size, size); }
      else { x.fillStyle = '#00f2fe'; x.font = `bold ${size * .6}px sans-serif`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText('Q', size / 2, size / 2); }
      return c.toDataURL('image/png'); };
    const base = location.origin + location.pathname;
    const m = { id: base, name: 'Q-Way Free Game Hub', short_name: 'Q-Way', start_url: base, scope: base.replace(/[^/]*$/, ''), display: 'standalone', background_color: '#05070a', theme_color: '#00f2fe',
      icons: [192, 512].map(s => ({ src: icon(s), sizes: `${s}x${s}`, type: 'image/png', purpose: 'any' })) };
    $('pwa-manifest').href = 'data:application/manifest+json,' + encodeURIComponent(JSON.stringify(m));
  }
  W.initPWA = function () {
    const img = new Image(); img.onload = () => setManifest(img); img.onerror = () => setManifest(null); img.src = './kiara.png';
    addEventListener('beforeinstallprompt', e => { e.preventDefault(); deferredPrompt = e; $('pwa-install-btn').classList.replace('hidden', 'flex'); });
    registerServiceWorkerWithUpdateFlow();
  };
  let updateAsked = false;
  W.triggerServiceWorkerUpdate = function () { updateAsked = true; waitingServiceWorker ? waitingServiceWorker.postMessage({ type: 'SKIP_WAITING' }) : location.reload(); };
  W.registerServiceWorkerWithUpdateFlow = async function () {
    if (!('serviceWorker' in navigator)) return;
    navigator.serviceWorker.addEventListener('controllerchange', () => { if (updateAsked) location.reload(); });
    try {
      const reg = await navigator.serviceWorker.register('./sw_New_.js');
      if (reg.waiting) showUpdateNowButton(reg.waiting);
      reg.addEventListener('updatefound', () => { const w = reg.installing; w && w.addEventListener('statechange', () => { if (w.state === 'installed' && navigator.serviceWorker.controller) showUpdateNowButton(w); }); });
    } catch (e) { console.warn('Service worker unavailable', e); }
  };

  /* ----- UI wiring ----- */
  addEventListener('DOMContentLoaded', () => {
    $('kiara-summon-btn').firstElementChild.outerHTML = avatar('w-8 h-8 text-sm');
    $('kiara-header-avatar').outerHTML = avatar('w-9 h-9');
    $('qway-profile').value = profile;
    if (isPhone) {
      $('qway-phone-row').classList.remove('hidden');
      const t = $('qway-phone-toggle'); t.checked = phoneAllowed();
      const apply = () => { $('qway-llm-controls').classList.toggle('opacity-40', !t.checked); $('qway-llm-controls').classList.toggle('pointer-events-none', !t.checked); };
      t.onchange = () => { safeStorageSet('qway_phone_ai', String(t.checked)); if (!t.checked) unloadSmolLM2Model(); apply(); }; apply();
    }
    dropBadMemories(); paintMode(); refreshMemory();
    addEventListener('online', () => qwayStartSemantic());
    // Load AI after the first paint so the page itself opens immediately.
    setTimeout(() => {
      if (!(navigator.connection && navigator.connection.saveData)) qwayStartSemantic();
      if (wanted === 'smollm2' && phoneAllowed() && safeStorageGet('qway_llm_ready', '') === $('smollm-model-select').value) downloadSmolLM2Model();
    }, 600);
  });
}

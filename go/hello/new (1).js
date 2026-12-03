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
        await generator(data.messages, { max_new_tokens: data.max || 110, do_sample: false, repetition_penalty: 1.15, streamer, stopping_criteria: stopper });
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
    (W.qwayChat || []).forEach(t => d.push({ id: 'chat_' + t.id, type: 'chat', text: `${t.role === 'user' ? 'The user said' : 'Kiara answered'}: ${t.text.slice(0, 280)}` }));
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
      const answer = await new Promise((res, rej) => {
        jobs.set(id, { res, rej, token: t => { p.textContent = t; box.scrollTop = box.scrollHeight; } });
        llm.postMessage({ type: 'GENERATE', id, messages: [
          { role: 'system', content: 'Your name is Kiara. You are the assistant inside Q-Way, an app that only lists free games from Steam and Epic Games. The person chatting is not you. Reply in at most two short sentences. Do not invent features or facts. If unsure, say you do not know.\nFacts:\n- ' + facts.join('\n- ') },
          ...recentTurns(question), { role: 'user', content: question }] });
      });
    } catch (e) { p.textContent = 'The AI model could not finish. The Fast answer above still applies.'; }
    remember('kiara', p.textContent); stop.remove(); llmBusy = false;
  };
  W.qwayFactsFor = async function (q, matches) {
    const hits = (await memory.search(q)).filter(h => h.type !== 'game' && h.type !== 'chat' && h.score > 0.15).slice(0, 3).map(h => h.text);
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

  /* =====================================================================
     AGENT: in SmolLM2 mode the model reads every message first and picks a command.
     The engine fills in details from the user's own words, checks the command, then runs it.
     ===================================================================== */
  const VERBS = ['search', 'taste', 'open', 'close', 'add', 'remove', 'details', 'compare', 'theme', 'reset', 'disk', 'store', 'export', 'import', 'clear_history', 'voice', 'single_tab', 'about', 'lists', 'chat'];
  const PLAN_PROMPT = 'You control the Q-Way free game app. Reply with ONE command line only.\nCommands:\nsearch (find or filter games)\ntaste (recommend for this user)\nopen wishlist|played|history|settings\nclose wishlist|game|compare|chat\nadd wishlist|liked|played\nremove wishlist|liked|played\ndetails (show one game)\ncompare\ntheme dark|light\nreset (clear filters)\ndisk (user states free space)\nstore (open store page)\nexport\nimport\nclear_history\nvoice on|off\nsingle_tab on|off\nabout who|what|why|free|pros|cons|cannot\nlists (tell what is saved)\nchat (anything else)';
  const SHOTS = [['offline rpg under 20gb', 'search'], ['show my wishlist', 'open wishlist'], ['shut the wishlist', 'close wishlist'], ['put warframe in my wishlist', 'add wishlist'], ['games i would enjoy', 'taste'], ['is this free?', 'about free'], ['make it bright', 'theme light'], ['tell me a joke', 'chat']];
  const norm = t => ' ' + String(t).toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim() + ' ';
  function findGames(text) {
    const t = norm(text);
    let found = gamesData.filter(g => t.includes(norm(g.title)));
    if (!found.length) found = gamesData.filter(g => { const w = norm(g.title).trim().split(' ')[0]; return w.length > 4 && !['phantasy', 'world'].includes(w) && t.includes(' ' + w + ' '); });
    if (!found.length) {
      const last = kiaraConversationMemory.lastTopGameIds || [];
      const idx = /\b(second|2nd)\b/.test(t) ? 1 : /\b(third|3rd)\b/.test(t) ? 2 : /\b(fourth|4th)\b/.test(t) ? 3 : /\blast (one|game)\b/.test(t) ? last.length - 1 : /\b(first|1st)\b/.test(t) ? 0 : -1;
      const id = idx >= 0 ? last[idx] : /\b(it|this|that)\b/.test(t) ? (kiaraFocus || last[0]) : null;
      const g = gamesData.find(x => x.id === id); if (g) found = [g];
    }
    return found;
  }
  const listName = l => /\blik(e|ed|es)\b/.test(l) ? 'liked' : /\bplayed\b/.test(l) ? 'played' : 'wishlist';
  /* Backup interpreter (also gives Fast mode the same controls). Returns a command string or null. */
  function ruleCommand(q) {
    const l = q.toLowerCase().trim();
    const panel = /\bwish ?list\b/.test(l) ? 'wishlist' : /\bplayed\b/.test(l) ? 'played' : /\bhistory\b/.test(l) ? 'history' : /\bsettings\b/.test(l) ? 'settings' : /\b(library|sidebar|menu)\b/.test(l) ? 'wishlist' : '';
    if (/\b(clear|delete|erase|wipe)\b.*\b(search )?history\b/.test(l)) return 'clear_history';
    if (/\b(close|hide|shut|dismiss|minimi[sz]e)\b/.test(l)) return 'close ' + (/compar/.test(l) ? 'compare' : /\b(chat|kiara|yourself)\b/.test(l) ? 'chat' : /\b(game|details|popup)\b/.test(l) ? 'game' : 'wishlist');
    if (/\b(remove|delete|take out|unlike)\b/.test(l) && findGames(q).length) return 'remove ' + (/\bunlike\b/.test(l) ? 'liked' : listName(l));
    if ((/\b(add|put|save|mark)\b/.test(l) || /^(i )?like\b/.test(l)) && findGames(q).length) return 'add ' + listName(l);
    if (/\b(export|backup)\b/.test(l)) return 'export';
    if (/\b(import|restore)\b/.test(l)) return 'import';
    if (/\b(open|show|view|go to|see)\b/.test(l) && panel && !/\bgames?\b.*\btaste\b/.test(l)) return 'open ' + panel;
    if (/\b(light|bright) (mode|theme)\b/.test(l)) return 'theme light';
    if (/\b(dark|night) (mode|theme)\b/.test(l)) return 'theme dark';
    if (/\b(reset|clear) (the )?(filters?|search|everything)\b/.test(l)) return 'reset';
    if (/\b(i have|my (free )?(space|disk|ssd|drive) is)\b.*\d+\s*gb/.test(l)) return 'disk';
    if (/\bstore( page)?\b/.test(l) && findGames(q).length) return 'store';
    if (/\bcompare\b/.test(l)) return 'compare';
    if (/\b(voice|speak|mute|unmute)\b/.test(l) && /\b(on|off|mute|unmute|stop)\b/.test(l)) return 'voice ' + (/\bunmute\b|\bon\b/.test(l) ? 'on' : 'off');
    if (/\bsingle tab\b/.test(l)) return 'single_tab ' + (/\b(off|disable)\b/.test(l) ? 'off' : 'on');
    if (/\b(details|tell me (more )?about|more about|info on)\b/.test(l) && findGames(q).length) return 'details';
    return null;
  }
  /* A model command only runs if the user's words give some support for it. */
  function plausible(cmd, q) {
    const l = q.toLowerCase(), [v, a] = cmd.split(' ');
    const has = r => r.test(l), game = findGames(q).length > 0;
    switch (v) {
      case 'search': return has(/game|demo|giveaway|free|gb|offline|online|steam|epic|shoot|fps|rpg|anime|surviv|action|adventure|world|find|show|play|search|filter|small|fast|only|sci/);
      case 'taste': return has(/taste|for me|recommend|suggest|enjoy|i like|i would|i might|surprise/);
      case 'open': return ['wishlist', 'played', 'history', 'settings'].includes(a) && has(/wish|play|histor|setting|library|menu|sidebar/);
      case 'close': return ['wishlist', 'game', 'compare', 'chat'].includes(a) && has(/close|hide|shut|dismiss|minimi|exit|go away/);
      case 'add': return game && ['wishlist', 'liked', 'played'].includes(a) && has(/add|put|save|mark|like|want|played|wish/) && !has(/remove|delete|unlike|don.?t/);
      case 'remove': return game && ['wishlist', 'liked', 'played'].includes(a) && has(/remove|delete|take|unlike|drop/);
      case 'details': case 'store': return game;
      case 'compare': return has(/compar|versus|\bvs\b|differen|better/);
      case 'theme': return ['dark', 'light'].includes(a) && has(/theme|mode|dark|light|bright|night/);
      case 'reset': return has(/reset|clear|start over|show all|everything/);
      case 'disk': return has(/\d/) && has(/space|disk|ssd|drive|storage|free/);
      case 'export': return has(/export|backup|download my/);
      case 'import': return has(/import|restore|upload/);
      case 'clear_history': return has(/histor/) && has(/clear|delete|erase|wipe|remove/);
      case 'voice': return ['on', 'off'].includes(a) && has(/voice|speak|mute|sound|talk|quiet/);
      case 'single_tab': return ['on', 'off'].includes(a) && has(/tab/);
      case 'about': return !!A[a] && has(/you|app|this|q.?way|free|pay|why|advantage|benefit|drawback|limit|solve|platform|kiara/);
      case 'lists': return has(/wish|liked|played|saved|list/);
      case 'chat': return true;
    }
    return false;
  }
  function parsePlan(out) {
    const line = String(out || '').toLowerCase().replace(/[`*"'.:]/g, ' ').trim().split('\n')[0].trim().split(/[\s|]+/);
    const i = line.findIndex(w => VERBS.includes(w));
    if (i < 0 || i > 2) return null;
    return [line[i], line[i + 1] || ''].join(' ').trim();
  }
  function askModel(messages, max, onToken, ms = 30000) {
    const id = ++seq;
    return new Promise((res, rej) => {
      const t = setTimeout(() => { llm && llm.postMessage({ type: 'STOP' }); }, ms);
      jobs.set(id, { res: v => { clearTimeout(t); res(v); }, rej: e => { clearTimeout(t); rej(e); }, token: onToken || (() => {}) });
      llm.postMessage({ type: 'GENERATE', id, messages, max });
    });
  }
  function setSidebar(open) {
    const sb = $('sidebar'); if (sb && sb.classList.contains('-translate-x-full') === open) toggleSidebar();
  }
  function confirmBubble(text, label, fn) {
    say(text);
    const b = document.createElement('button'); b.type = 'button'; b.textContent = label;
    b.className = 'ml-9 px-3 py-1.5 rounded-lg bg-neonCyan text-darkBg text-xs font-bold';
    b.onclick = () => { b.remove(); fn(); };
    $('kiara-messages').appendChild(b); $('kiara-messages').scrollTop = 1e9;
  }
  async function runSearch(q, compare) {
    const intent = parseNaturalLanguageIntent(q);
    Object.assign(intent, { queryTokens: intent.queryTokens || [] });
    if (intent.maxSizeGB === undefined) Object.assign(intent, { maxSizeGB: null, minSizeGB: null, offlineOnly: false, onlineOnly: false, platform: null, freeType: null, matchedCategory: null });
    if (/\b(fits?|my (space|ssd|disk|drive))\b/i.test(q) && freeDiskGB) intent.maxSizeGB = freeDiskGB;
    recordSearchHistory(q);
    await qwayPrepareSemantic(q);
    let pool = gamesData.filter(g => (!intent.offlineOnly || /offline|single/i.test(g.playMode)) && (!intent.onlineOnly || !/^offline$/i.test(g.playMode)) &&
      (intent.maxSizeGB == null || g.sizeGB <= intent.maxSizeGB) && (intent.minSizeGB == null || g.sizeGB >= intent.minSizeGB) &&
      (!intent.platform || g.platform.toLowerCase() === intent.platform.toLowerCase()) && (!intent.freeType || g.freeType === intent.freeType));
    const genre = (q.match(/shooter|fps|rpg|anime|survival|open[ -]world|adventure|sci-?fi|racing|strategy|puzzle|horror/i) || [])[0];
    if (genre) {
      const key = genre.toLowerCase().replace('fps', 'shooter').replace('open-world', 'open world').replace(/sci-?fi/, 'sc-fi');
      const narrowed = pool.filter(g => `${g.genre} ${g.features}`.toLowerCase().includes(key));
      if (narrowed.length) pool = narrowed; else say(`No ${genre} title matched, so these are the closest other matches.`);
    }
    if (!pool.length) return say('No free game in the catalog matches all of those limits. Try a bigger size or fewer filters.');
    const scored = pool.map(game => { const vec = extractHybridFeatureVector(game, intent); return { game, score: 0.55 * mlpRanker.predict(vec) + 0.45 * vec[7], why: buildExplainableSentence(game, vec, intent) }; }).sort((a, b) => b.score - a.score);
    const named = findGames(q);
    const top = compare && named.length >= 2 ? named.slice(0, 3).map(game => ({ game, score: 1, why: game.genre })) : scored.slice(0, 4);
    kiaraConversationMemory.turnCount++;
    Object.assign(kiaraConversationMemory, { lastTopGameIds: top.map(m => m.game.id), offlineOnly: intent.offlineOnly, onlineOnly: intent.onlineOnly, maxSizeGB: intent.maxSizeGB, minSizeGB: intent.minSizeGB, platform: intent.platform, freeType: intent.freeType });
    if (compare) {
      if (top.length < 2) return say('I need at least two games to compare. Name them, or search first.');
      compareList = top.slice(0, 3).map(m => m.game);
      const badge = $('compare-badge'); badge.textContent = compareList.length; badge.classList.remove('hidden');
      renderGames(); openCompareModal(); return say('Comparing ' + titles(compareList) + '.');
    }
    applyKiaraControlToApp(intent, scored, top);
    appendKiaraResponseBubble(escapeHtml(`I found ${scored.length} match${scored.length > 1 ? 'es' : ''}. Top picks: ${titles(top.map(m => m.game))}.`), top);
  }
  async function execute(cmd, q) {
    const [v, a] = cmd.split(' '), games = findGames(q), g = games[0];
    const lists = { wishlist: () => wishlist, liked: () => liked, played: () => downloaded };
    const toggles = { wishlist: toggleWishlist, liked: toggleLike, played: toggleDownloaded };
    switch (v) {
      case 'search': return runSearch(q, false);
      case 'compare': {
        if (games.length >= 2 || !compareList.length || games.length) return runSearch(q, true);
        openCompareModal(); return say('Opened the comparison.');
      }
      case 'taste': return showTaste();
      case 'open':
        if (a === 'settings') { $('kiara-settings-drawer').classList.remove('hidden'); return say('Opened my settings.'); }
        switchSidebarTab(a === 'played' ? 'downloaded' : a); setSidebar(true); return say(`Opened your ${a}.`);
      case 'close':
        if (a === 'chat') return toggleKiaraPanel(false);
        if (a === 'game') closeGameModal(); else if (a === 'compare') closeCompareModal(); else { setSidebar(false); $('kiara-settings-drawer').classList.add('hidden'); }
        return say('Closed.');
      case 'add': case 'remove': {
        if (!g) return say('Which game? Please say its name.');
        const there = lists[a]().some(x => x.id === g.id);
        if (there === (v === 'add')) return say(`${g.title} is ${there ? 'already in' : 'not in'} your ${a === 'wishlist' ? a : a + ' list'}.`);
        toggles[a](g.id); return say(`${v === 'add' ? 'Added' : 'Removed'} ${g.title} ${v === 'add' ? 'to' : 'from'} your ${a === 'wishlist' ? a : a + ' list'}.`);
      }
      case 'details': if (!g) return say('Which game?'); openGameModal(g.id); return say(`${g.title}: ${g.features} ${g.approxSize}, ${g.playMode}, ${g.platform}.`);
      case 'store': if (!g) return say('Which game?'); return confirmBubble(`Ready to open the store page for ${g.title}.`, 'Open store page', () => openStoreLink(g.storeUrl, g.title, g.id));
      case 'theme': setThemeMode(a); return say(`Switched to ${a} theme.`);
      case 'reset': resetKiaraControl(); return say('Filters cleared.');
      case 'disk': {
        const n = parseFloat((q.match(/(\d+(?:\.\d+)?)\s*(?:gb|gig)?/i) || [])[1]); if (!n) return say('How many GB are free?');
        updateFreeDiskSpace(n); $('free-disk-input').value = n; return say(`Saved: ${n} GB free. Ask "games that fit my space".`);
      }
      case 'export': exportWishlist(); return say('Exported your lists.');
      case 'import': return confirmBubble('Choose a backup file to import.', 'Choose file', triggerWishlistImport);
      case 'clear_history': return confirmBubble('This deletes your saved search history.', 'Yes, clear it', () => { clearSearchHistory(); say('Search history cleared.'); });
      case 'voice': if (kiaraVoiceEnabled !== (a === 'on')) toggleKiaraVoice(); return say(`Voice ${a}.`);
      case 'single_tab': if (singleTabMode !== (a === 'on')) toggleSingleTabMode(); return say(`Single tab mode ${a}.`);
      case 'about': return say(A[a]());
      case 'lists': return say(A.lists());
    }
  }
  function userBubble(q, quiet) {
    if (!quiet) toggleKiaraPanel(true);
    const d = document.createElement('div'); d.className = 'flex justify-end';
    d.innerHTML = `<div class="max-w-[85%] px-3.5 py-2.5 rounded-2xl bg-gradient-to-r from-neonCyan/20 to-purple-500/25 border border-neonCyan/30 text-xs">${escapeHtml(q)}</div>`;
    $('kiara-messages').appendChild(d); $('kiara-messages').scrollTop = 1e9;
  }
  function tag(text) {
    const d = document.createElement('div'); d.className = 'ml-9 text-[10px] font-mono text-neonCyan opacity-80'; d.textContent = text;
    $('kiara-messages').appendChild(d); $('kiara-messages').scrollTop = 1e9; return d;
  }
  async function agentTurn(q) {
    userBubble(q); ensureCatalogAvailable(); extractAndSaveMemories(q);
    const note = tag('AI is reading your request…');
    llmBusy = true;
    let cmd = null, raw = '';
    try {
      raw = await askModel([{ role: 'system', content: PLAN_PROMPT }, ...SHOTS.flatMap(([u, c]) => [{ role: 'user', content: u }, { role: 'assistant', content: c }]), { role: 'user', content: q.slice(0, 300) }], 8);
      cmd = parsePlan(raw);
    } catch (e) {}
    llmBusy = false;
    let by = 'AI command';
    const backup = ruleCommand(q);
    // "chat" for a clear app request, or a command the words don't support, goes to the backup interpreter.
    if (!cmd || !plausible(cmd, q) || (cmd === 'chat' && backup)) { cmd = backup; by = 'Backup command (AI answer was unclear)'; }
    if (cmd && cmd !== 'chat') { note.textContent = `${by}: ${cmd}`; return execute(cmd, q); }
    const rule = RULES.find(r => r[1].test(q.toLowerCase().trim()));
    const looksGame = /\b(games?|demos?|giveaways?|\d+\s*gb|offline|steam|epic|shooter|rpg|anime|survival)\b/i.test(q) || findGames(q).length;
    if (!rule && looksGame) { note.textContent = 'Backup command: search'; return runSearch(q, false); }
    note.remove();
    const facts = await qwayFactsFor(q, []);
    facts.splice(2, 0, ...(await recall(q)).slice(0, 3).map(h => h.text));
    if (rule) facts.unshift(A[rule[0]]());
    facts.unshift(A.who()); if (userName()) facts.push(`The person chatting is called ${userName()}. That is not your name.`);
    await qwayStreamAnswer(q, facts.slice(0, 7));
  }
  /* =====================================================================
     CHAT MEMORY: every turn is saved on this device, searched by meaning (RAG),
     and used to resolve follow-ups about earlier messages.
     ===================================================================== */
  W.qwayChat = safeStorageGet('qway_chat_v1', []);
  let kiaraFocus = null, restoring = false;
  const saved = safeStorageGet('qway_chat_state_v1', null);
  if (saved) { Object.assign(kiaraConversationMemory, saved.memory); kiaraFocus = saved.focus; }
  function saveState() { safeStorageSet('qway_chat_state_v1', { memory: kiaraConversationMemory, focus: kiaraFocus }); }
  function remember(role, text, games) {
    text = String(text || '').replace(/<[^>]*>/g, ' ').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&').replace(/\*\*/g, '').replace(/\s+/g, ' ').trim();
    if (!text || restoring) return;
    const ids = (games || []).map(m => m.game.id);
    if (ids.length) { kiaraConversationMemory.lastTopGameIds = ids; kiaraConversationMemory.turnCount++; kiaraFocus = ids[0]; }
    const full = ids.length ? `${text} Games shown: ${(games).map(m => m.game.title).join(', ')}.` : text;
    W.qwayChat.push({ id: Date.now() + '_' + (++seq), role, text: full.slice(0, 600), games: ids });
    if (W.qwayChat.length > 300) W.qwayChat.splice(0, W.qwayChat.length - 300);
    safeStorageSet('qway_chat_v1', W.qwayChat); saveState(); refreshSoon();
  }
  const baseBubble = W.appendKiaraResponseBubble;
  W.appendKiaraResponseBubble = function (text, matches) { baseBubble(text, matches); remember('kiara', text, matches); };
  function recentTurns(question) {
    const list = W.qwayChat.slice();
    while (list.length && (list[list.length - 1].role !== 'user' || list[list.length - 1].text !== question)) list.pop();
    list.pop(); // the current question itself
    return list.slice(-4).map(t => ({ role: t.role === 'user' ? 'user' : 'assistant', content: t.text.slice(0, 220) }));
  }
  async function recall(q) {
    const old = W.qwayChat.slice(0, -1).filter(t => t.text !== q);
    const topic = q.toLowerCase().replace(/\b(do|you|remember|did|i|we|ever|what|ask|asked|say|said|tell|told|mention|mentioned|talk|talked|discuss|discussed|show|showed|about|earlier|before|the|my|me)\b/g, ' ').replace(/[?]/g, ' ').replace(/\s+/g, ' ').trim() || q;
    const meta = /\b(remember|what did|repeat|talk about|From our chat|Your previous message)\b/i;
    const hits = (await memory.search(topic)).filter(h => h.type === 'chat' && h.score > 0.25 && !h.text.endsWith(': ' + q) && !meta.test(h.text));
    return hits.filter(h => old.some(t => h.id === 'chat_' + t.id)).slice(0, 4);
  }
  const quote = t => t.length > 220 ? t.slice(0, 220) + '…' : t;
  /* Returns true when the message is about the earlier conversation and has been handled. */
  async function followUp(q) {
    const l = q.toLowerCase().trim(), before = W.qwayChat.slice(0, -1);
    const asked = before.filter(t => t.role === 'user'), answered = before.filter(t => t.role === 'kiara');
    if (/\b(forget|clear|delete|erase|wipe)\b.*\b(chat|conversation)\b/.test(l)) { confirmBubble('This deletes my memory of our chat.', 'Yes, forget it', W.qwayForgetChat); return true; }
    if (/\bwhat (did|was) (i|my)\b.*\b(ask|asked|say|said|question|message)\b|\bmy (last|previous) (question|message)\b/.test(l) && !/\babout\b/.test(l)) {
      say(asked.length ? `Your previous message was: "${quote(asked[asked.length - 1].text)}"` : 'This is your first message.'); return true; }
    if (/\bwhat did you (just )?(say|tell|answer)\b(?!.*\babout\b)|\brepeat (that|it)\b|\bsay (that|it) again\b/.test(l)) {
      say(answered.length ? `I said: ${quote(answered[answered.length - 1].text)}` : "I haven't said anything yet."); return true; }
    if (/\bwhat (did|have) we (talk|talked|discuss|discussed|chat|chatted)\b(?!.*\babout (the )?\w{4,})|\bsummar(y|ise|ize)\b.*\b(chat|conversation)\b/.test(l)) {
      say(asked.length ? 'You asked me: ' + asked.slice(-8).map(t => `"${t.text.slice(0, 70)}"`).join(', ') + '.' : 'We have only just started.'); return true; }
    if (/\b(do you remember|did (i|we|you) (ever )?(ask|say|tell|mention|talk|discuss|show)|what did (i|you|we) .*about|earlier|before)\b/.test(l)) {
      const h = await recall(q);
      say(h.length ? 'From our chat: ' + h.map(x => quote(x.text.replace(/^The user said/, 'you said').replace(/^Kiara answered/, 'I answered'))).join(' | ') : "I couldn't find that in our saved chat.");
      return true; }
    const last = (kiaraConversationMemory.lastTopGameIds || []).map(id => gamesData.find(g => g.id === id)).filter(Boolean);
    if (!last.length) return false;
    const cards = (list, text) => appendKiaraResponseBubble(escapeHtml(text), list.map(game => ({ game, score: 1, why: game.genre })));
    const plural = /\b(them|those|these|all of (it|them)|both)\b/.test(l);
    const extreme = l.match(/\b(smallest|lightest|least storage|biggest|largest|heaviest)\b/);
    if (extreme && !/\bgames?\b.*\b(under|steam|epic)\b/.test(l)) {
      const small = /small|light|least/.test(extreme[1]);
      const g = [...last].sort((a, b) => small ? a.sizeGB - b.sizeGB : b.sizeGB - a.sizeGB)[0];
      cards([g], `Of the last games, ${g.title} is the ${small ? 'smallest' : 'largest'} at ${g.approxSize}.`); kiaraConversationMemory.lastTopGameIds = last.map(x => x.id); kiaraFocus = g.id; saveState(); return true; }
    if (/\b(show|list|see)\b.*\b(them|those|these|results|last games)\b.*|\bshow (that|the) list again\b/.test(l)) { cards(last, 'Here they are again.'); return true; }
    if (plural && /\b(add|save|put|remove|delete)\b/.test(l)) {
      const adding = !/\b(remove|delete)\b/.test(l), name = listName(l);
      const targets = /\bboth\b/.test(l) ? last.slice(0, 2) : last;
      const arr = () => name === 'liked' ? liked : name === 'played' ? downloaded : wishlist;
      const toggle = name === 'liked' ? toggleLike : name === 'played' ? toggleDownloaded : toggleWishlist;
      targets.forEach(g => { if (arr().some(x => x.id === g.id) !== adding) toggle(g.id); });
      say(`${adding ? 'Added' : 'Removed'} ${titles(targets)} ${adding ? 'to' : 'from'} your ${name} list.`); return true; }
    if (plural && /\bcompare\b/.test(l)) {
      if (last.length < 2) { say('I only showed one game, so name another to compare.'); return true; }
      compareList = last.slice(0, 3); const b = $('compare-badge'); b.textContent = compareList.length; b.classList.remove('hidden');
      renderGames(); openCompareModal(); say('Comparing ' + titles(compareList) + '.'); return true; }
    if (/\bwhich\b.*\b(them|those|these|ones?)\b/.test(l) && /\b(offline|online|steam|epic|demo)\b/.test(l)) {
      const k = l.match(/\b(offline|online|steam|epic|demo)\b/)[1];
      const m = last.filter(g => k === 'demo' ? g.freeType === 'demo' : k === 'steam' || k === 'epic' ? g.platform.toLowerCase().includes(k) : g.playMode.toLowerCase().includes(k));
      m.length ? cards(m, `These match "${k}": ${titles(m)}.`) : say(`None of the last games match "${k}".`); return true; }
    if (/^(only|just|and|but|what about|how about)\b.*\b(offline|online|steam|epic|demos?|\d+\s*gb|under|below)\b|\bonly (the )?\w+ ones\b/.test(l)) { await runSearch(q, false); return true; }
    return false;
  }
  const isFollowUp = q => /\b(chat|conversation|remember|earlier|before|previous|last|did (i|you|we)|have we|what did|repeat|again|them|those|these|both|ones?|smallest|biggest|largest|lightest|heaviest|least storage)\b|^(only|just|and|but|what about|how about)\b/i.test(q);
  W.qwayForgetChat = function () {
    W.qwayChat.length = 0; kiaraFocus = null; resetKiaraMemory();
    safeStorageSet('qway_chat_v1', []); saveState(); $('kiara-messages').innerHTML = ''; refreshSoon(); showToast('Chat memory cleared.');
  };
  function restoreChat() {
    if (!W.qwayChat.length) return;
    const voice = kiaraVoiceEnabled; kiaraVoiceEnabled = false; restoring = true;
    $('kiara-messages').innerHTML = '';
    W.qwayChat.slice(-30).forEach(t => {
      if (t.role === 'user') return userBubble(t.text, true);
      const m = (t.games || []).map(id => gamesData.find(g => g.id === id)).filter(Boolean).map(game => ({ game, score: 1, why: game.genre }));
      baseBubble(escapeHtml(t.text.split(' Games shown: ')[0]), m);
    });
    kiaraVoiceEnabled = voice; restoring = false;
  }
  let restored = false;
  const baseLoaded = W.onCatalogLoaded;
  W.onCatalogLoaded = function () { baseLoaded(); if (!restored) { restored = true; restoreChat(); } };

  const fastPipeline = W.processKiaraCommand;
  let queue = Promise.resolve();
  W.processKiaraCommand = function (q, openDrawer = true) {
    queue = queue.then(async () => {
      ensureCatalogAvailable();
      remember('user', q);
      const named = findGames(q);
      const ai = wanted === 'smollm2' && smollmLoaded;
      const shown = () => userBubble(q);
      if (isFollowUp(q)) {
        shown(); const mark = $('kiara-messages').lastElementChild;
        if (await followUp(q)) return;
        mark.remove();
      }
      if (named.length === 1) { kiaraFocus = named[0].id; saveState(); }
      if (ai) return agentTurn(q);
      const cmd = ruleCommand(q); // Fast mode: same controls, no model
      if (cmd) { shown(); return execute(cmd, q); }
      return fastPipeline(q, openDrawer);
    }).catch(e => { console.error(e); llmBusy = false; say('Sorry, that action failed.'); });
    return queue;
  };

  /* =====================================================================
     MISSING PICTURES: other Steam addresses, then Wikipedia, then a title card.
     Found addresses are remembered, so the search happens once per game.
     ===================================================================== */
  const IMG_KEY = 'qway_images_v1';
  const found = safeStorageGet(IMG_KEY, {});
  const searching = new Map();
  const wrongStandIn = g => FALLBACK_IMAGES.includes(g.thumbnail) && !g.thumbnail.includes(`/apps/${g.appId}/`);
  const steamId = g => g.appId || (String(g.storeUrl || '').match(/\/app\/(\d+)/) || [])[1] || '';
  const plain = t => String(t).toLowerCase().replace(/\(.*?\)/g, ' ').replace(/\b(the|demo|free to play|video game)\b/g, ' ').replace(/[^a-z0-9]+/g, '');
  function titleCard(title) {
    const t = String(title || 'Free game').replace(/[<>&"']/g, ' ').slice(0, 34);
    return 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="460" height="215"><rect width="460" height="215" fill="#111a2e"/><text x="230" y="112" fill="#00f2fe" font-family="sans-serif" font-size="22" font-weight="bold" text-anchor="middle">${t}</text><text x="230" y="145" fill="#8b93a7" font-family="sans-serif" font-size="12" text-anchor="middle">picture not available</text></svg>`);
  }
  W.qwayImage = g => {
    const hit = found[g.title];
    if (hit && hit.url) return hit.url;
    return !g.thumbnail || wrongStandIn(g) ? 'data:image/png;base64,missing' : g.thumbnail; // an invalid address starts the finder
  };
  const loads = url => new Promise(res => { const i = new Image(); const t = setTimeout(() => res(false), 7000); i.onload = () => { clearTimeout(t); res(i.naturalWidth > 50); }; i.onerror = () => { clearTimeout(t); res(false); }; i.src = url; });
  async function fromWikipedia(title) {
    const clean = title.replace(/\b(demo)\b/ig, '').trim();
    const u = 'https://en.wikipedia.org/w/api.php?action=query&format=json&origin=*&generator=search&gsrlimit=5&prop=pageimages&piprop=thumbnail&pithumbsize=640&pilicense=any&gsrsearch=' + encodeURIComponent(clean + ' video game');
    const r = await fetch(u, { signal: AbortSignal.timeout(8000) });
    if (!r.ok) throw new Error('wikipedia ' + r.status);
    const pages = Object.values(((await r.json()).query || {}).pages || {}).sort((a, b) => a.index - b.index);
    const want = plain(clean);
    const page = pages.find(p => p.thumbnail && plain(p.title) === want); // exact title only, to avoid another game's picture
    return page ? page.thumbnail.source : '';
  }
  let active = 0; const line = [];
  const slot = () => new Promise(res => { const go = () => { active++; res(); }; active < 3 ? go() : line.push(go); });
  const free = () => { active--; line.length && line.shift()(); };
  function findImage(g, broken) {
    if (searching.has(g.title)) return searching.get(g.title);
    const job = (async () => {
      await slot();
      try {
        const id = steamId(g);
        const tries = id ? ['header.jpg', 'capsule_616x353.jpg', 'library_600x900.jpg'].flatMap(f => [`https://shared.cloudflare.steamstatic.com/store_item_assets/steam/apps/${id}/${f}`, `https://cdn.cloudflare.steamstatic.com/steam/apps/${id}/${f}`]) : [];
        for (const url of tries) if (url !== broken && await loads(url)) return url;
        const wiki = await fromWikipedia(g.title);
        return wiki && await loads(wiki) ? wiki : '';
      } finally { free(); }
    })().then(url => {
      if (url || navigator.onLine) { found[g.title] = { url, at: Date.now() }; safeStorageSet(IMG_KEY, found); }
      return url;
    }).catch(() => '').finally(() => searching.delete(g.title));
    searching.set(g.title, job);
    return job;
  }
  W.qwayFixImage = async function (img) {
    const id = Number(img.dataset.game);
    const g = gamesData.find(x => x.id === id) || [...wishlist, ...downloaded].find(x => x.id === id);
    const broken = img.getAttribute('src');
    img.onerror = null; img.removeAttribute('onerror');
    if (!g) { img.src = titleCard(img.alt); return; }
    img.src = titleCard(g.title);
    const old = found[g.title];
    if (old && old.url === broken) { if (!navigator.onLine) return; delete found[g.title]; }
    else if (old && !old.url && Date.now() - old.at < 86400000) return; // nothing found today
    if (!navigator.onLine) { img.dataset.retry = '1'; return; }
    const url = await findImage(g, broken);
    if (url) img.src = url;
  };
  addEventListener('online', () => document.querySelectorAll('img[data-retry]').forEach(i => { delete i.dataset.retry; qwayFixImage(i); }));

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

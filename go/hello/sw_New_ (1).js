/* Offline support. Bump VERSION whenever you change any app file. */
const VERSION = 'qway-v5';
const SHELL = ['./new.html', './new.js', './memory.js'];
const OPTIONAL = ['./kiara.png', './games.json'];
const CDN = [
  'https://cdn.tailwindcss.com/',
  'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css',
  'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/webfonts/fa-solid-900.woff2',
  'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/webfonts/fa-regular-400.woff2',
  'https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/webfonts/fa-brands-400.woff2'
];
self.addEventListener('install', e => e.waitUntil((async () => {
  const c = await caches.open(VERSION);
  await c.addAll(SHELL);
  await Promise.allSettled(OPTIONAL.map(u => c.add(u)));
  await Promise.allSettled(CDN.map(async u => {
    let r; try { r = await fetch(u, { mode: 'cors' }); } catch (x) { r = await fetch(u, { mode: 'no-cors' }); }
    if (r.ok || r.type === 'opaque') await c.put(u, r);
  }));
})()));
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (k.startsWith('qway-') && k !== VERSION && k !== 'qway-runtime') await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('message', e => { if (e.data && e.data.type === 'SKIP_WAITING') self.skipWaiting(); });
self.addEventListener('fetch', e => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== 'GET' || !url.protocol.startsWith('http') || req.headers.has('range')) return;
  if (/huggingface\.co$|\.hf\.co$/.test(url.hostname)) return; // model files are cached by Transformers.js itself
  const same = url.origin === location.origin;
  const staticHost = /(^|\.)(cdn\.tailwindcss\.com|cdnjs\.cloudflare\.com|cdn\.jsdelivr\.net|upload\.wikimedia\.org|steamstatic\.com)$/.test(url.hostname);
  if (!same && !staticHost) return;
  if (url.pathname.endsWith('.mp4')) return;
  e.respondWith((async () => {
    const save = async (name, r) => { if (r.ok || r.type === 'opaque') { const c = await caches.open(name); await c.put(req, r.clone()).catch(() => {}); } return r; };
    if (same && url.pathname.endsWith('games.json')) { // newest catalog when online
      try { return await save(VERSION, await fetch(req)); } catch (x) { return (await caches.match(req, { ignoreSearch: true })) || Response.error(); }
    }
    const hit = await caches.match(req, { ignoreSearch: same });
    if (hit) return hit; // instant from cache
    try { return await save(same ? VERSION : 'qway-runtime', await fetch(req)); }
    catch (x) { if (req.mode === 'navigate') return (await caches.match('./new.html')) || Response.error(); return Response.error(); }
  })());
});

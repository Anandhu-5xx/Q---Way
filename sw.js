const CACHE_VERSION = "qway-v2026.12.02-1";
const SHELL_CACHE = `qway-shell-${CACHE_VERSION}`;
const DATA_CACHE = `qway-data-${CACHE_VERSION}`;
const SHELL_FILES = ["./", "./w.html", "./smollm-worker.js"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then((cache) => cache.addAll(SHELL_FILES))
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((k) => ![SHELL_CACHE, DATA_CACHE].includes(k))
            .map((k) => caches.delete(k))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("message", (event) => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  // Let Transformers.js / Hugging Face Hub manage its own browser cache
  if (url.hostname.includes("huggingface.co")) return;

  if (url.pathname.endsWith("/games.json")) {
    event.respondWith(
      caches.open(DATA_CACHE).then(async (cache) => {
        try {
          const fresh = await fetch(request);
          if (fresh.ok) cache.put(request, fresh.clone());
          return fresh;
        } catch (e) {
          return (await cache.match(request)) || Response.error();
        }
      })
    );
    return;
  }

  event.respondWith(
    caches.match(request).then((cached) => cached || fetch(request))
  );
});

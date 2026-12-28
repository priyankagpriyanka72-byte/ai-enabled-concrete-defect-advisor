const CACHE_NAME = "concrete-advisor-v5";
const STATIC_URLS = [
  "/",
  "/manifest.json",
  "/static/manifest.json",
  "/static/images/logo.svg",
  "/static/images/app_icon_192.png",
  "/static/images/app_icon_512.png",
  "/static/css/style.css",
  "/static/js/script.js"
];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(STATIC_URLS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", event => {
  const url = event.request.url;
  if (event.request.method !== "GET" || url.includes("/api/") || url.includes("/healthz")) {
    return;
  }
  // Network-first so app updates always arrive while keeping PWA installability & offline shell fallback.
  event.respondWith(
    fetch(event.request)
      .then(resp => {
        if (resp && resp.ok && resp.type === "basic") {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(event.request, copy)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(event.request))
  );
});

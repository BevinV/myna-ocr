// GitHub Pages cannot send the two headers that browsers require for multi-threading; this adds them to this folder's files.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  if(new URL(e.request.url).origin !== location.origin) return;
  e.respondWith(fetch(e.request).then((r) => {
    if(!r.status) return r;
    const h = new Headers(r.headers);
    h.set("Cross-Origin-Opener-Policy", "same-origin"); h.set("Cross-Origin-Embedder-Policy", "credentialless"); h.set("Cross-Origin-Resource-Policy", "same-origin");
    return new Response(r.body, {status:r.status, statusText:r.statusText, headers:h});
  }));
});

// Service worker da página das UBSs: funciona sem internet com a última previsão salva.
// A previsão (previsao.json) vem sempre da rede quando há conexão; o resto, do cache.
// Ao mudar index.html ou os ícones, troque a VERSAO para os celulares atualizarem.
const VERSAO = "candiota-48h-v1";
const ARQUIVOS = [
  "./",
  "index.html",
  "manifest.webmanifest",
  "icone-192.png",
  "icone-512.png",
  "icone-apple.png",
];

self.addEventListener("install", (evento) => {
  evento.waitUntil(caches.open(VERSAO).then((cache) => cache.addAll(ARQUIVOS)));
  self.skipWaiting();
});

self.addEventListener("activate", (evento) => {
  evento.waitUntil(
    caches.keys().then((nomes) =>
      Promise.all(nomes.filter((n) => n !== VERSAO).map((n) => caches.delete(n)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (evento) => {
  const url = new URL(evento.request.url);
  if (evento.request.method !== "GET" || url.origin !== self.location.origin) return;

  if (url.pathname.endsWith("previsao.json")) {
    // Rede primeiro: a previsão mais nova; sem conexão, a última salva
    evento.respondWith(
      fetch(evento.request)
        .then((resposta) => {
          const copia = resposta.clone();
          caches.open(VERSAO).then((cache) => cache.put(evento.request, copia));
          return resposta;
        })
        .catch(() => caches.match(evento.request))
    );
    return;
  }

  evento.respondWith(
    caches.match(evento.request).then((salvo) => salvo || fetch(evento.request))
  );
});

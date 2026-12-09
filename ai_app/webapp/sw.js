const CACHE_NAME = 'smart-glasses-v2';

const APP_SHELL_ASSETS = [
  './',
  './index.html',
  './styles.css',
  './app.js',
  './manifest.webmanifest',
  './mappings.json',
  './assets/kn/clear.mp3',
  './assets/kn/close.mp3',
  './assets/kn/door.mp3',
  './assets/kn/left.mp3',
  './assets/kn/obstacle.mp3',
  './assets/kn/person.mp3',
  './assets/kn/right.mp3',
  './assets/kn/stairs.mp3',
  './assets/kn/vehicle.mp3',
  './assets/sfx/clear_chime.mp3',
  './assets/sfx/lang.mp3',
  './assets/sfx/low_light_cue.mp3',
  './assets/sfx/mute.mp3',
  './assets/sfx/startup.mp3',
  './assets/sfx/unmute.mp3',
  './assets/sfx/urgent.mp3'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL_ASSETS))
  );
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);

  // Never intercept local ESP32 hardware endpoints or Gemini API calls
  if (
    event.request.method !== 'GET' ||
    url.pathname.endsWith('/capture') ||
    url.pathname.endsWith('/gps') ||
    url.pathname.endsWith('/alert') ||
    url.pathname.endsWith('/status') ||
    url.port === '81' ||
    url.hostname.includes('generativelanguage.googleapis.com')
  ) {
    return;
  }

  // Cache-first for local shell + TF.js CDN scripts/model shards so offline hotspot works
  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) {
        return cached;
      }
      return fetch(event.request).then((response) => {
        if (response && (response.ok || response.type === 'opaque')) {
          const clone = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
        }
        return response;
      });
    })
  );
});

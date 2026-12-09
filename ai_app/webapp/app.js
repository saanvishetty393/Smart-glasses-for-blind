/* Smart Glasses AI Companion — Mobile Web App (PWA)
 * Integrates:
 *  - ESP32-CAM (/capture, /gps, /alert, /status) + Phone Camera fallback + Demo mode
 *  - Offline TensorFlow.js COCO-SSD obstacle detection + simulation mappings.json rules
 *  - Web Audio API stereo panning with the exact Kannada & SFX simulation MP3 clips
 *  - Hands-free Web Speech API voice commands + optional Gemini Vision scene/text reading
 *  - GPS SOS emergency sharing via WhatsApp / SMS
 */

const DEFAULT_MAPPINGS = {
  target_objects: {
    person: 'person',
    car: 'vehicle',
    motorcycle: 'vehicle',
    bus: 'vehicle',
    truck: 'vehicle',
    bicycle: 'vehicle',
    train: 'vehicle',
    chair: 'obstacle',
    bench: 'obstacle',
    couch: 'obstacle',
    'dining table': 'obstacle',
    'potted plant': 'obstacle',
    'fire hydrant': 'obstacle',
    suitcase: 'obstacle',
    dog: 'obstacle',
    cow: 'obstacle',
    horse: 'obstacle',
    sheep: 'obstacle',
    cat: 'obstacle'
  },
  priorities: {
    vehicle: 100,
    stairs: 95,
    close: 90,
    person: 70,
    door: 50,
    obstacle: 45
  },
  proximity: {
    close_area_ratio: 0.22,
    close_height_ratio: 0.65
  }
};

const KN_CLIPS = [
  'clear',
  'close',
  'door',
  'left',
  'obstacle',
  'person',
  'right',
  'stairs',
  'vehicle'
];

const SFX_CLIPS = [
  'clear_chime',
  'lang',
  'low_light_cue',
  'mute',
  'startup',
  'unmute',
  'urgent'
];

const STORAGE_KEY = 'smart_glasses_ai_settings_v2';

const defaultSettings = {
  source: 'esp32',
  espUrl: 'http://10.141.120.109',
  intervalMs: 200, // target time between frames: 200 ms = 5 fps
  modelBase: 'lite_mobilenet_v2',
  sosPhone: '',
  sosChannel: 'whatsapp',
  geminiKey: '',
  stereoEnabled: true,
  speakDirection: true,
  espBeepEnabled: true,
  englishFallback: false
};

function loadSettings() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...defaultSettings };
    return { ...defaultSettings, ...JSON.parse(raw) };
  } catch {
    return { ...defaultSettings };
  }
}

function saveSettings(cfg) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
  } catch {
    // Ignore storage quota errors
  }
}

function normalizeBaseUrl(url) {
  return String(url || '').trim().replace(/\/+$/, '');
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 3500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal, mode: 'cors' });
  } finally {
    clearTimeout(timer);
  }
}

/* ============================================================================
 * Web Audio Engine (Reuses Simulation Kannada & SFX MP3s + Stereo Panning)
 * ============================================================================ */
class SimulationAudioEngine {
  constructor() {
    this.ctx = null;
    this.buffers = new Map();
    this.activeSources = [];
    this.sequenceId = 0;
    this.muted = false;
    this.spatialEnabled = true;
    this.speakDirection = true;
    this.englishFallback = false;
    this.cooldownSeconds = 5.0;
    this.urgentCooldownSeconds = 2.5;
    this.lastTriggered = new Map();
    this.lastUrgency = new Map();
    this.playing = false;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  async preloadAll() {
    this.ensureContext();
    const loads = [];
    for (const key of KN_CLIPS) {
      loads.push(this.loadClip(`kn:${key}`, `./assets/kn/${key}.mp3`));
    }
    for (const key of SFX_CLIPS) {
      loads.push(this.loadClip(`sfx:${key}`, `./assets/sfx/${key}.mp3`));
    }
    await Promise.allSettled(loads);
  }

  async loadClip(id, url) {
    try {
      const res = await fetch(url);
      if (!res.ok) return;
      const arr = await res.arrayBuffer();
      const decoded = await this.ctx.decodeAudioData(arr);
      this.buffers.set(id, decoded);
    } catch {
      // Fallback handled at playback time
    }
  }

  stop() {
    this.sequenceId += 1;
    for (const src of this.activeSources) {
      try {
        src.stop();
      } catch {
        // Ignore already stopped source
      }
    }
    this.activeSources = [];
    this.playing = false;
  }

  speakText(text) {
    if (!('speechSynthesis' in window) || !text) return;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.05;
      utter.pitch = 1.0;
      window.speechSynthesis.speak(utter);
    } catch {
      // Ignore TTS error on unsupported platforms
    }
  }

  cooldownRemaining(alertKey, urgency = 'ahead') {
    const now = performance.now() / 1000;
    const last = this.lastTriggered.get(alertKey);
    if (last === undefined) return 0;
    if (urgency === 'close' && this.lastUrgency.get(alertKey) !== 'close') {
      return 0;
    }
    const windowSec = urgency === 'close' ? this.urgentCooldownSeconds : this.cooldownSeconds;
    return Math.max(0, windowSec - (now - last));
  }

  async playBuffer(id, pan = 0, seqToken = this.sequenceId) {
    if (seqToken !== this.sequenceId) return;
    const ctx = this.ensureContext();
    const buffer = this.buffers.get(id);
    if (!buffer) return;

    await new Promise((resolve) => {
      if (seqToken !== this.sequenceId) {
        resolve();
        return;
      }
      const source = ctx.createBufferSource();
      source.buffer = buffer;

      // Scale pan to +/-0.82 so single-earbud users still hear opposite side
      const clampedPan = Math.max(-0.82, Math.min(0.82, this.spatialEnabled ? pan : 0));
      if (typeof ctx.createStereoPanner === 'function') {
        const panner = ctx.createStereoPanner();
        panner.pan.value = clampedPan;
        source.connect(panner);
        panner.connect(ctx.destination);
      } else {
        source.connect(ctx.destination);
      }

      this.activeSources.push(source);
      source.onended = () => {
        this.activeSources = this.activeSources.filter((s) => s !== source);
        resolve();
      };
      source.start(0);
    });
  }

  async playSequence(items, { interrupt = false } = {}) {
    if (!items.length) return;
    if (interrupt) {
      this.stop();
    } else if (this.playing) {
      return;
    }

    const token = ++this.sequenceId;
    this.playing = true;
    try {
      for (const [id, pan] of items) {
        if (token !== this.sequenceId) break;
        await this.playBuffer(id, pan, token);
      }
    } finally {
      if (token === this.sequenceId) {
        this.playing = false;
      }
    }
  }

  async playEarcon(name, pan = 0, interrupt = false) {
    if (!interrupt && this.playing) return false;
    await this.playSequence([[`sfx:${name}`, pan]], { interrupt });
    return true;
  }

  async triggerAlert(
    alertKey,
    {
      bypassCooldown = false,
      pan = 0,
      zone = 'center',
      urgency = 'ahead',
      includeDirection = false,
      interrupt = false,
      isManual = false
    } = {}
  ) {
    if (this.muted && !isManual) return false;
    if (!bypassCooldown && this.cooldownRemaining(alertKey, urgency) > 0) return false;
    if (!interrupt && this.playing) return false;

    const now = performance.now() / 1000;
    this.lastTriggered.set(alertKey, now);
    this.lastUrgency.set(alertKey, urgency);

    const sequence = [];
    if (urgency === 'close') {
      sequence.push(['sfx:urgent', pan]);
    }
    sequence.push([`kn:${alertKey}`, pan]);
    if (includeDirection && this.speakDirection && (zone === 'left' || zone === 'right')) {
      sequence.push([`kn:${zone}`, pan]);
    }

    if (this.englishFallback) {
      const dirWord = zone === 'center' ? 'ahead' : `on ${zone}`;
      const prefix = urgency === 'close' ? 'Close ' : '';
      this.speakText(`${prefix}${alertKey} ${dirWord}`);
    }

    await this.playSequence(sequence, { interrupt });
    return true;
  }

  async describeScene(detections) {
    if (!detections.length) {
      if (this.englishFallback) {
        this.speakText('Path clear');
      }
      await this.playSequence(
        [
          ['sfx:clear_chime', 0],
          ['kn:clear', 0]
        ],
        { interrupt: true }
      );
      return 'Path clear';
    }

    const sequence = [];
    const summaryParts = [];
    for (const det of detections.slice(0, 2)) {
      if (det.urgency === 'close' && !sequence.length) {
        sequence.push(['sfx:urgent', det.pan]);
      }
      sequence.push([`kn:${det.alertKey}`, det.pan]);
      if (det.zone === 'left' || det.zone === 'right') {
        sequence.push([`kn:${det.zone}`, det.pan]);
      } else if (det.urgency === 'close' && det.alertKey !== 'close') {
        sequence.push(['kn:close', det.pan]);
      }
      summaryParts.push(`${det.alertKey} (${det.zone}${det.urgency === 'close' ? ', CLOSE' : ''})`);
    }

    const summary = summaryParts.join(', ');
    if (this.englishFallback) {
      this.speakText(summary);
    }
    await this.playSequence(sequence, { interrupt: true });
    return summary;
  }
}

/* ============================================================================
 * Detection Mapping, Spatial Geometry & Stabilizer (Mirrors main.py)
 * ============================================================================ */
function computeZoneAndPan(x1, x2, frameWidth) {
  const w = Math.max(1, frameWidth);
  const cxNorm = (x1 + x2) / 2 / w;
  const pan = Math.max(-1, Math.min(1, (cxNorm - 0.5) * 2));
  if (cxNorm < 0.35) return { zone: 'left', pan };
  if (cxNorm > 0.65) return { zone: 'right', pan };
  return { zone: 'center', pan: Math.abs(pan) < 0.25 ? 0 : pan };
}

function computeUrgency(bbox, frameWidth, frameHeight, proximity) {
  const [x, y, bw, bh] = bbox;
  const fw = Math.max(1, frameWidth);
  const fh = Math.max(1, frameHeight);
  const areaRatio = (Math.max(1, bw) * Math.max(1, bh)) / (fw * fh);
  const heightRatio = Math.max(1, bh) / fh;
  const isClose =
    areaRatio >= (proximity.close_area_ratio ?? 0.22) ||
    heightRatio >= (proximity.close_height_ratio ?? 0.65);
  return { urgency: isClose ? 'close' : 'ahead', areaRatio, x1: x, y1: y, x2: x + bw, y2: y + bh };
}

class DetectionStabilizer {
  constructor(confirmFrames = 2, windowMs = 2800) {
    this.confirmFrames = confirmFrames;
    this.windowMs = windowMs;
    this.hits = new Map();
  }

  isConfirmed(det) {
    const now = performance.now();
    if (det.urgency === 'close' && det.priority >= 90) {
      this.hits.set(det.alertKey, [now]);
      return true;
    }
    const prev = (this.hits.get(det.alertKey) || []).filter((t) => now - t <= this.windowMs);
    prev.push(now);
    this.hits.set(det.alertKey, prev);
    return prev.length >= this.confirmFrames;
  }
}

/* ============================================================================
 * Main Application Controller
 * ============================================================================ */
const state = {
  settings: loadSettings(),
  mappings: DEFAULT_MAPPINGS,
  model: null,
  modelReady: false,
  running: false,
  scanTimer: null,
  phoneStream: null,
  lastDetections: [],
  darkFrames: 0,
  lastLowLightAt: 0,
  lastEspBeepAt: 0,
  lastGps: null,
  recognition: null,
  listening: false,
  demoTick: 0,
  cycleStartedAt: 0,
  frameTimes: []
};

const audio = new SimulationAudioEngine();
// At ~5 fps an object must be seen in 3 frames within 1.5 s before it is announced
const stabilizer = new DetectionStabilizer(3, 1500);

// DOM Elements
const els = {
  connectionSummary: document.getElementById('connection-summary'),
  modelBadge: document.getElementById('model-badge'),
  lightBadge: document.getElementById('light-badge'),
  gpsBadge: document.getElementById('gps-badge'),
  fpsBadge: document.getElementById('fps-badge'),
  video: document.getElementById('phone-video'),
  canvas: document.getElementById('vision-canvas'),
  feedPlaceholder: document.getElementById('feed-placeholder'),
  alertReadout: document.querySelector('.alert-readout'),
  lastAlertText: document.getElementById('last-alert-text'),
  detectedList: document.getElementById('detected-list'),
  startStopBtn: document.getElementById('start-stop-btn'),
  describeBtn: document.getElementById('describe-btn'),
  voiceCmdBtn: document.getElementById('voice-cmd-btn'),
  muteBtn: document.getElementById('mute-btn'),
  readGeminiBtn: document.getElementById('read-gemini-btn'),
  gpsBtn: document.getElementById('gps-btn'),
  sosBtn: document.getElementById('sos-btn'),
  testEspAlertBtn: document.getElementById('test-esp-alert-btn'),
  toggleStereo: document.getElementById('toggle-stereo'),
  toggleDirection: document.getElementById('toggle-direction'),
  toggleEspBeep: document.getElementById('toggle-esp-beep'),
  toggleEnglishTts: document.getElementById('toggle-english-tts'),
  openSettingsBtn: document.getElementById('open-settings-btn'),
  settingsDialog: document.getElementById('settings-dialog'),
  settingsForm: document.getElementById('settings-form'),
  cfgSource: document.getElementById('cfg-source'),
  cfgEspUrl: document.getElementById('cfg-esp-url'),
  cfgInterval: document.getElementById('cfg-interval'),
  cfgModel: document.getElementById('cfg-model'),
  cfgSosPhone: document.getElementById('cfg-sos-phone'),
  cfgSosChannel: document.getElementById('cfg-sos-channel'),
  cfgGeminiKey: document.getElementById('cfg-gemini-key')
};

const ctx2d = els.canvas.getContext('2d', { willReadFrequently: true });

function setConnectionStatus(text, tone = 'idle') {
  if (els.connectionSummary.textContent !== text) els.connectionSummary.textContent = text;
  els.connectionSummary.dataset.state = tone;
}

function setAlertBanner(text, urgency = 'ahead') {
  if (els.lastAlertText.textContent !== text) els.lastAlertText.textContent = text;
  els.alertReadout.dataset.urgency = urgency;
}

function recordFrame() {
  const now = performance.now();
  state.frameTimes.push(now);
  state.frameTimes = state.frameTimes.filter((t) => now - t <= 2000);
  const fps = state.frameTimes.length > 1
    ? (state.frameTimes.length - 1) / ((now - state.frameTimes[0]) / 1000)
    : 0;
  els.fpsBadge.textContent = `${fps.toFixed(1)} fps`;
}

function setBadge(el, text, tone = '') {
  el.textContent = text;
  if (tone) {
    el.dataset.tone = tone;
  } else {
    delete el.dataset.tone;
  }
}

async function loadMappings() {
  try {
    const res = await fetch('./mappings.json');
    if (res.ok) {
      state.mappings = await res.json();
    }
  } catch {
    state.mappings = DEFAULT_MAPPINGS;
  }
}

// Known photo of a person, used to check the AI gives sane results on this phone.
// Some phone GPUs (e.g. Samsung Xclipse, some Mali) load the model fine on WebGL
// but return zero detections, so we test each backend and fall back if needed.
const PROBE_IMG = './test_imgs/portrait-of-handsome-smiling-young-man-studio-shot.jpg';
const BACKEND_ORDER = ['webgl', 'wasm', 'cpu'];
const BACKEND_LABEL = { webgl: 'GPU', wasm: 'WASM', cpu: 'CPU' };

async function loadProbeImage() {
  try {
    const img = new Image();
    img.src = PROBE_IMG;
    await img.decode();
    return img;
  } catch {
    return null;
  }
}

async function modelPassesProbe(model, img) {
  try {
    const preds = await model.detect(img, 5, 0.3);
    return preds.some((p) => p.class === 'person');
  } catch {
    return false;
  }
}

async function tryBackend(name) {
  const tf = window.tf;
  if (!tf) return false;
  if (name === 'wasm') {
    if (!tf.wasm) return false;
    tf.wasm.setWasmPaths('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/');
  }
  try {
    const ok = await tf.setBackend(name);
    if (!ok) return false;
    await tf.ready();
    return tf.getBackend() === name;
  } catch {
    return false;
  }
}

function initModel() {
  if (state.modelReady) return Promise.resolve(true);
  // boot() and startAssistant() both call this; share one load
  if (!state.modelLoading) {
    state.modelLoading = loadModelWithFallback().finally(() => {
      state.modelLoading = null;
    });
  }
  return state.modelLoading;
}

async function loadModelWithFallback() {
  if (typeof window.cocoSsd === 'undefined' || typeof window.tf === 'undefined') {
    setBadge(els.modelBadge, 'AI: not loaded (needs internet once)', 'danger');
    return false;
  }
  const base = state.settings.modelBase === 'mobilenet_v2' ? 'mobilenet_v2' : 'lite_mobilenet_v2';
  const kind = base === 'mobilenet_v2' ? 'accurate' : 'fast';
  const probe = await loadProbeImage();
  let fallbackModel = null;
  let fallbackBackend = null;

  for (const backend of BACKEND_ORDER) {
    setBadge(els.modelBadge, `AI: loading (${BACKEND_LABEL[backend]})…`, 'warn');
    if (!(await tryBackend(backend))) continue;
    let model;
    try {
      model = await window.cocoSsd.load({ base });
    } catch {
      continue;
    }
    // Without the probe photo (e.g. offline), trust the first backend that loads
    if (!probe || (await modelPassesProbe(model, probe))) {
      if (fallbackModel) fallbackModel.dispose();
      state.model = model;
      state.modelReady = true;
      state.backend = backend;
      setBadge(els.modelBadge, `AI: ${kind} · ${BACKEND_LABEL[backend]}`, 'ok');
      console.info(`[AI] using ${backend} backend (${base})`);
      return true;
    }
    console.warn(`[AI] ${backend} backend failed the self-test (no person found in probe photo)`);
    if (!fallbackModel) {
      fallbackModel = model;
      fallbackBackend = backend;
    } else {
      model.dispose();
    }
  }

  if (fallbackModel) {
    // Nothing passed; keep the first one that loaded so the app still runs
    await tryBackend(fallbackBackend);
    state.model = fallbackModel;
    state.modelReady = true;
    state.backend = fallbackBackend;
    setBadge(els.modelBadge, `AI: ${kind} · ${BACKEND_LABEL[fallbackBackend]} (self-test failed)`, 'warn');
    return true;
  }
  setBadge(els.modelBadge, 'AI: Load Failed', 'danger');
  return false;
}

function syncAudioSwitches() {
  audio.spatialEnabled = els.toggleStereo.checked;
  audio.speakDirection = els.toggleDirection.checked;
  audio.englishFallback = els.toggleEnglishTts.checked;

  state.settings.stereoEnabled = els.toggleStereo.checked;
  state.settings.speakDirection = els.toggleDirection.checked;
  state.settings.espBeepEnabled = els.toggleEspBeep.checked;
  state.settings.englishFallback = els.toggleEnglishTts.checked;
  saveSettings(state.settings);
}

function applySettingsToUi() {
  els.toggleStereo.checked = state.settings.stereoEnabled;
  els.toggleDirection.checked = state.settings.speakDirection;
  els.toggleEspBeep.checked = state.settings.espBeepEnabled;
  els.toggleEnglishTts.checked = state.settings.englishFallback;

  els.cfgSource.value = state.settings.source;
  els.cfgEspUrl.value = state.settings.espUrl;
  // Pick the closest scan-speed option to the saved value
  const intervalOptions = [...els.cfgInterval.options].map((o) => Number(o.value));
  const savedInterval = Number(state.settings.intervalMs) || 200;
  els.cfgInterval.value = String(
    intervalOptions.reduce((a, b) => (Math.abs(b - savedInterval) < Math.abs(a - savedInterval) ? b : a))
  );
  els.cfgModel.value = state.settings.modelBase;
  els.cfgSosPhone.value = state.settings.sosPhone;
  els.cfgSosChannel.value = state.settings.sosChannel;
  els.cfgGeminiKey.value = state.settings.geminiKey;

  syncAudioSwitches();
}

/* ============================================================================
 * Frame Acquisition (ESP32-CAM / Phone Camera / Offline Demo)
 * ============================================================================ */
async function ensurePhoneCamera() {
  if (state.phoneStream) return true;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setAlertBanner('Phone camera API unavailable on this browser', 'close');
    return false;
  }
  try {
    state.phoneStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    els.video.srcObject = state.phoneStream;
    await els.video.play();
    return true;
  } catch {
    setAlertBanner('Camera permission denied or unavailable', 'close');
    return false;
  }
}

function stopPhoneCamera() {
  if (!state.phoneStream) return;
  for (const track of state.phoneStream.getTracks()) {
    track.stop();
  }
  state.phoneStream = null;
  els.video.srcObject = null;
}

async function captureEspFrame() {
  const base = normalizeBaseUrl(state.settings.espUrl);
  const res = await fetchWithTimeout(`${base}/capture?t=${Date.now()}`, {}, 3200);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const blob = await res.blob();
  const bitmap = await createImageBitmap(blob);
  els.canvas.width = bitmap.width;
  els.canvas.height = bitmap.height;
  ctx2d.drawImage(bitmap, 0, 0);
  bitmap.close();
}

function drawDemoFrame() {
  const w = 640;
  const h = 480;
  els.canvas.width = w;
  els.canvas.height = h;
  ctx2d.fillStyle = '#182230';
  ctx2d.fillRect(0, 0, w, h);

  // Subtle perspective floor
  ctx2d.fillStyle = '#253449';
  ctx2d.beginPath();
  ctx2d.moveTo(0, h);
  ctx2d.lineTo(w * 0.28, h * 0.45);
  ctx2d.lineTo(w * 0.72, h * 0.45);
  ctx2d.lineTo(w, h);
  ctx2d.closePath();
  ctx2d.fill();

  state.demoTick = (state.demoTick + 1) % 4;
  ctx2d.fillStyle = '#cbd5e1';
  ctx2d.font = 'bold 20px system-ui, sans-serif';
  ctx2d.fillText('DEMO CANVAS MODE (No Camera Required)', 24, 42);
  ctx2d.font = '16px system-ui, sans-serif';
  ctx2d.fillText('Use Simulation Buttons (1-5) or Describe Now to test audio.', 24, 72);
}

async function acquireFrame() {
  const src = state.settings.source;
  if (src === 'esp32') {
    await captureEspFrame();
    setConnectionStatus('Glasses camera connected', 'active');
    return true;
  }
  if (src === 'phone') {
    const ok = await ensurePhoneCamera();
    if (!ok) return false;
    if (els.video.readyState >= 2) {
      els.canvas.width = els.video.videoWidth || 640;
      els.canvas.height = els.video.videoHeight || 480;
      ctx2d.drawImage(els.video, 0, 0, els.canvas.width, els.canvas.height);
      setConnectionStatus('Phone camera active', 'active');
      return true;
    }
    return false;
  }
  drawDemoFrame();
  setConnectionStatus('Demo mode', 'active');
  return true;
}

/* ============================================================================
 * Brightness Check & Overlay Rendering
 * ============================================================================ */
function checkLowLight() {
  const w = els.canvas.width;
  const h = els.canvas.height;
  const data = ctx2d.getImageData(0, 0, w, h).data;
  let sum = 0;
  let samples = 0;
  // Sample every 16th pixel for fast mobile execution
  for (let i = 0; i < data.length; i += 64) {
    sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    samples += 1;
  }
  const meanLuma = samples > 0 ? sum / samples : 128;
  const isDark = meanLuma < 40;
  if (isDark) {
    state.darkFrames += 1;
  } else {
    state.darkFrames = 0;
  }
  const lowLight = state.darkFrames >= 2;
  setBadge(els.lightBadge, lowLight ? 'Light: LOW' : 'Light: OK', lowLight ? 'warn' : 'ok');

  if (lowLight && !audio.muted) {
    const now = performance.now() / 1000;
    if (now - state.lastLowLightAt >= 8.0) {
      state.lastLowLightAt = now;
      audio.playEarcon('low_light_cue', 0, false);
    }
  }
  return lowLight;
}

// The OV2640 image is often washed out (low contrast, glare), which pushes
// person scores below the cutoff. Stretch each colour channel so its 1st-99th
// percentile spans 0-255. Measured on live glasses frames: +5 to +20 points on
// person confidence.
function enhanceContrast() {
  const w = els.canvas.width;
  const h = els.canvas.height;
  const img = ctx2d.getImageData(0, 0, w, h);
  const d = img.data;
  const lo = [0, 0, 0];
  const scale = [1, 1, 1];
  const step = 16; // sample every 4th pixel for the histogram
  const n = d.length / step;
  for (let ch = 0; ch < 3; ch++) {
    const hist = new Uint32Array(256);
    for (let i = ch; i < d.length; i += step) hist[d[i]] += 1;
    let acc = 0;
    let low = 0;
    let high = 255;
    for (let v = 0; v < 256; v++) {
      acc += hist[v];
      if (acc > n * 0.01) { low = v; break; }
    }
    acc = 0;
    for (let v = 255; v >= 0; v--) {
      acc += hist[v];
      if (acc > n * 0.01) { high = v; break; }
    }
    // Skip near-flat channels so noise in a dark/blank frame isn't amplified
    if (high - low < 24) return;
    lo[ch] = low;
    scale[ch] = 255 / (high - low);
  }
  for (let i = 0; i < d.length; i += 4) {
    d[i] = (d[i] - lo[0]) * scale[0];
    d[i + 1] = (d[i + 1] - lo[1]) * scale[1];
    d[i + 2] = (d[i + 2] - lo[2]) * scale[2];
  }
  ctx2d.putImageData(img, 0, 0);
}

// Minimum confidence per alert type. People and vehicles use a lower cutoff
// because the glasses camera is blurry; the 3-frame stabilizer filters one-offs.
const DEFAULT_MIN_SCORE = { vehicle: 0.4, person: 0.4, obstacle: 0.5 };

function drawGuidesAndBoxes(detections) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  const xLeft = w * 0.35;
  const xRight = w * 0.65;

  ctx2d.save();
  ctx2d.strokeStyle = 'rgba(148, 163, 184, 0.55)';
  ctx2d.lineWidth = 1.5;
  ctx2d.setLineDash([6, 6]);
  ctx2d.beginPath();
  ctx2d.moveTo(xLeft, 0);
  ctx2d.lineTo(xLeft, h);
  ctx2d.moveTo(xRight, 0);
  ctx2d.lineTo(xRight, h);
  ctx2d.stroke();
  ctx2d.setLineDash([]);

  const fontPx = Math.max(14, Math.round(w / 32));
  ctx2d.font = `bold ${fontPx}px system-ui, sans-serif`;
  ctx2d.fillStyle = 'rgba(226, 232, 240, 0.85)';
  ctx2d.fillText('LEFT', 10, fontPx + 6);
  ctx2d.fillText('CENTER', xLeft + 10, fontPx + 6);
  ctx2d.fillText('RIGHT', xRight + 10, fontPx + 6);

  for (const det of detections) {
    const [x, y, bw, bh] = det.bbox;
    const color = det.urgency === 'close' ? '#ef4444' : '#10b981';
    ctx2d.strokeStyle = color;
    ctx2d.lineWidth = 3;
    ctx2d.strokeRect(x, y, bw, bh);

    const tag = `${det.rawLabel} · ${det.zone}${det.urgency === 'close' ? ' · CLOSE' : ''} ${Math.round(det.conf * 100)}%`;
    const textW = ctx2d.measureText(tag).width + 10;
    const labelY = Math.max(fontPx + 10, y - 6);
    ctx2d.fillStyle = 'rgba(11, 17, 26, 0.85)';
    ctx2d.fillRect(x, labelY - fontPx - 4, textW, fontPx + 8);
    ctx2d.fillStyle = color;
    ctx2d.fillText(tag, x + 5, labelY - 2);
  }
  ctx2d.restore();
}

/* ============================================================================
 * Hardware Calls (/alert, /gps) & SOS
 * ============================================================================ */
async function triggerEspAlert(level = 'normal') {
  const base = normalizeBaseUrl(state.settings.espUrl);
  try {
    await fetchWithTimeout(`${base}/alert?level=${encodeURIComponent(level)}`, {}, 1800);
    return true;
  } catch {
    return false;
  }
}

async function fetchGpsData() {
  const base = normalizeBaseUrl(state.settings.espUrl);
  try {
    const res = await fetchWithTimeout(`${base}/gps`, {}, 2500);
    if (res.ok) {
      const data = await res.json();
      state.lastGps = data;
      const badgeTone = data.source === 'live' ? 'ok' : 'warn';
      setBadge(els.gpsBadge, `GPS: ${data.source.toUpperCase()} (${data.satellites ?? 0})`, badgeTone);
      return data;
    }
  } catch {
    // Fall back to phone GPS below
  }

  if ('geolocation' in navigator) {
    try {
      const pos = await new Promise((resolve, reject) =>
        navigator.geolocation.getCurrentPosition(resolve, reject, {
          enableHighAccuracy: true,
          timeout: 3500
        })
      );
      const data = {
        lat: pos.coords.latitude,
        lon: pos.coords.longitude,
        satellites: 0,
        source: 'phone_gps',
        label: 'Phone GPS',
        maps_url: `https://maps.google.com/?q=${pos.coords.latitude.toFixed(6)},${pos.coords.longitude.toFixed(6)}`
      };
      state.lastGps = data;
      setBadge(els.gpsBadge, 'GPS: PHONE', 'ok');
      return data;
    } catch {
      // Ignore geolocation error
    }
  }

  setBadge(els.gpsBadge, 'GPS: Offline', 'danger');
  return state.lastGps;
}

async function handleWhereAmI() {
  const data = await fetchGpsData();
  if (!data) {
    setAlertBanner('GPS unavailable from glasses and phone', 'close');
    audio.speakText('GPS location is currently unavailable');
    return;
  }
  const msg = `${data.label}: ${Number(data.lat).toFixed(5)}, ${Number(data.lon).toFixed(5)} (${data.source})`;
  setAlertBanner(msg, 'ahead');
  audio.speakText(
    data.source === 'live'
      ? `Live GPS ready with ${data.satellites} satellites`
      : `Using ${data.source} location coordinates`
  );
}

async function handleSos() {
  audio.playEarcon('urgent', 0, true);
  triggerEspAlert('sos');
  const data = await fetchGpsData();
  const lat = data ? Number(data.lat).toFixed(6) : '12.914100';
  const lon = data ? Number(data.lon).toFixed(6) : '74.856000';
  const mapsUrl = `https://maps.google.com/?q=${lat},${lon}`;
  const body = `EMERGENCY SOS from Smart Glasses user. Location (${data?.source || 'fallback'}): ${mapsUrl}`;

  setAlertBanner(`SOS Ready: ${mapsUrl}`, 'close');
  audio.speakText('Sending emergency SOS location');

  const phone = String(state.settings.sosPhone || '').replace(/[^\d+]/g, '');
  if (state.settings.sosChannel === 'sms') {
    window.location.href = `sms:${phone}?body=${encodeURIComponent(body)}`;
  } else {
    const cleanWa = phone.replace(/^\+/, '');
    const waUrl = cleanWa
      ? `https://wa.me/${cleanWa}?text=${encodeURIComponent(body)}`
      : `https://wa.me/?text=${encodeURIComponent(body)}`;
    window.open(waUrl, '_blank', 'noopener');
  }
}

/* ============================================================================
 * Detection Loop & Gemini Vision Scene Reader
 * ============================================================================ */
async function runDetectionCycle() {
  if (!state.running) return;
  state.cycleStartedAt = performance.now();
  try {
    const ok = await acquireFrame();
    if (!ok) {
      scheduleNextScan();
      return;
    }
    els.feedPlaceholder.hidden = true;
    recordFrame();

    const lowLight = checkLowLight();
    let mapped = [];
    let rawSeen = '';

    if (state.modelReady && state.model && state.settings.source !== 'demo') {
      if (!lowLight) enhanceContrast();
      // Detect with a low threshold so the screen can show weak guesses for
      // diagnosis; only mapped objects above their per-type cutoff become alerts.
      const allPreds = await state.model.detect(els.canvas, 10, 0.25);
      rawSeen = allPreds
        .slice(0, 3)
        .map((p) => `${p.class} ${Math.round(p.score * 100)}%`)
        .join(', ');
      const { target_objects: targetObjects, priorities, proximity } = state.mappings;
      const minScore = { ...DEFAULT_MIN_SCORE, ...(state.mappings.min_score || {}) };
      for (const pred of allPreds) {
        const alertKey = targetObjects[pred.class];
        if (!alertKey) continue;
        if (pred.score < (minScore[alertKey] ?? 0.48)) continue;
        const { urgency, areaRatio, x1, x2 } = computeUrgency(
          pred.bbox,
          els.canvas.width,
          els.canvas.height,
          proximity
        );
        const { zone, pan } = computeZoneAndPan(x1, x2, els.canvas.width);
        mapped.push({
          alertKey,
          rawLabel: pred.class,
          conf: pred.score,
          bbox: pred.bbox,
          zone,
          pan,
          urgency,
          areaRatio,
          priority: priorities[alertKey] ?? 0
        });
      }

      mapped.sort((a, b) => {
        const uDiff = (b.urgency === 'close' ? 1 : 0) - (a.urgency === 'close' ? 1 : 0);
        if (uDiff !== 0) return uDiff;
        const pDiff = (priorities[b.alertKey] ?? b.priority) - (priorities[a.alertKey] ?? a.priority);
        if (pDiff !== 0) return pDiff;
        return b.areaRatio * b.conf - a.areaRatio * a.conf;
      });
    }

    state.lastDetections = mapped;
    drawGuidesAndBoxes(mapped);

    const summaryText = mapped.length
      ? mapped
          .slice(0, 3)
          .map((d) => `${d.alertKey} (${d.zone}${d.urgency === 'close' ? ', CLOSE' : ''})`)
          .join(', ')
      : 'None';
    const frameInfo = `${els.canvas.width}×${els.canvas.height}`;
    els.detectedList.textContent =
      `Detected: ${summaryText}` +
      (mapped.length ? '' : ` · AI saw: ${rawSeen || 'nothing'} · frame ${frameInfo}`);

    if (mapped.length && !lowLight) {
      const top = mapped[0];
      if (stabilizer.isConfirmed(top)) {
        const fired = await audio.triggerAlert(top.alertKey, {
          pan: top.pan,
          zone: top.zone,
          urgency: top.urgency,
          includeDirection: true
        });
        if (fired) {
          setAlertBanner(
            `${top.alertKey.toUpperCase()} — ${top.zone.toUpperCase()} (${top.urgency.toUpperCase()})`,
            top.urgency
          );
          if (top.urgency === 'close' && state.settings.espBeepEnabled) {
            const now = performance.now();
            if (now - state.lastEspBeepAt > 2500) {
              state.lastEspBeepAt = now;
              triggerEspAlert('urgent');
            }
          }
        }
      }
    }
  } catch (err) {
    setConnectionStatus('Can’t reach camera — retrying', 'error');
    setAlertBanner('Camera not reachable. Check the glasses are on and on the same hotspot.', 'ahead');
  }

  scheduleNextScan();
}

function scheduleNextScan() {
  if (!state.running) return;
  // Aim for a steady frame rate: subtract the time this cycle already took
  // (capture + detection), so 200 ms really gives ~5 fps when the phone keeps up.
  const target = Math.max(100, Number(state.settings.intervalMs) || 200);
  const elapsed = performance.now() - (state.cycleStartedAt || 0);
  state.scanTimer = setTimeout(runDetectionCycle, Math.max(0, target - elapsed));
}

async function startAssistant() {
  audio.ensureContext();
  await audio.preloadAll();
  await initModel();

  state.running = true;
  els.startStopBtn.setAttribute('aria-pressed', 'true');
  els.startStopBtn.textContent = 'Stop Assistant';
  setConnectionStatus('Starting…', 'active');
  setAlertBanner('Assistant on', 'ahead');
  await audio.playEarcon('startup', 0, true);

  fetchGpsData();
  runDetectionCycle();
}

function stopAssistant() {
  state.running = false;
  if (state.scanTimer) {
    clearTimeout(state.scanTimer);
    state.scanTimer = null;
  }
  stopPhoneCamera();
  audio.stop();
  els.startStopBtn.setAttribute('aria-pressed', 'false');
  els.startStopBtn.textContent = 'Start Assistant';
  setConnectionStatus('Paused', 'idle');
  state.frameTimes = [];
  els.fpsBadge.textContent = '0 fps';
  setAlertBanner('Assistant paused', 'ahead');
}

async function handleDescribeNow() {
  audio.ensureContext();
  if (!state.running) {
    try {
      await acquireFrame();
      els.feedPlaceholder.hidden = true;
    } catch {
      // Speak last known detections if frame capture fails
    }
  }
  const summary = await audio.describeScene(state.lastDetections);
  setAlertBanner(`Describe: ${summary}`, state.lastDetections[0]?.urgency || 'ahead');
}

async function handleGeminiRead() {
  const apiKey = String(state.settings.geminiKey || '').trim();
  if (!apiKey) {
    setAlertBanner('Add a Gemini API Key in Settings to use AI Read / Scene', 'ahead');
    audio.speakText('Add a Gemini API key in Settings for scene reading');
    return;
  }

  audio.ensureContext();
  try {
    if (!state.running) {
      await acquireFrame();
      els.feedPlaceholder.hidden = true;
    }
  } catch {
    // Use existing canvas content
  }

  const dataUrl = els.canvas.toDataURL('image/jpeg', 0.8);
  const base64Data = dataUrl.split(',')[1];
  setAlertBanner('Reading scene with Gemini AI...', 'ahead');

  try {
    const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${encodeURIComponent(apiKey)}`;
    const res = await fetchWithTimeout(
      endpoint,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contents: [
            {
              parts: [
                {
                  text: 'You are assisting a visually impaired person wearing smart glasses. In 1 or 2 short, clear sentences, state any immediate hazards (stairs, doors, vehicles, obstacles), their direction (left, ahead, right), and read any visible sign text or currency.'
                },
                {
                  inline_data: {
                    mime_type: 'image/jpeg',
                    data: base64Data
                  }
                }
              ]
            }
          ]
        })
      },
      12000
    );

    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const payload = await res.json();
    const reply =
      payload?.candidates?.[0]?.content?.parts?.map((p) => p.text).join(' ').trim() ||
      'No scene description returned.';
    setAlertBanner(reply, 'ahead');
    audio.speakText(reply);
  } catch (err) {
    setAlertBanner(`Gemini Read failed (${err.message}). Offline detector still works.`, 'close');
    audio.speakText('Online scene reading failed. Using offline obstacle detection.');
  }
}

/* ============================================================================
 * Voice Commands (Web Speech API)
 * ============================================================================ */
function processVoiceTranscript(raw) {
  const cmd = raw.toLowerCase().trim();
  setAlertBanner(`Heard: "${cmd}"`, 'ahead');

  if (cmd.includes('sos') || cmd.includes('help') || cmd.includes('emergency')) {
    handleSos();
    return;
  }
  if (cmd.includes('where') || cmd.includes('location') || cmd.includes('gps')) {
    handleWhereAmI();
    return;
  }
  if (cmd.includes('read') || cmd.includes('gemini') || cmd.includes('text') || cmd.includes('sign')) {
    handleGeminiRead();
    return;
  }
  if (cmd.includes('describe') || cmd.includes('ahead') || cmd.includes('scan') || cmd.includes('what')) {
    handleDescribeNow();
    return;
  }
  if (cmd.includes('unmute') || cmd.includes('resume')) {
    if (audio.muted) toggleMute();
    return;
  }
  if (cmd.includes('mute') || cmd.includes('quiet') || cmd.includes('silence')) {
    if (!audio.muted) toggleMute();
    return;
  }
  if (cmd.includes('stop')) {
    if (state.running) stopAssistant();
    return;
  }
  if (cmd.includes('start')) {
    if (!state.running) startAssistant();
    return;
  }
  audio.speakText('Command not recognized. Say describe, read, mute, location, or SOS.');
}

function toggleVoiceCommand() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    setAlertBanner('Voice commands not supported in this browser; use large buttons.', 'ahead');
    audio.speakText('Voice commands unavailable in this browser');
    return;
  }

  if (state.listening && state.recognition) {
    state.recognition.stop();
    return;
  }

  const rec = new SpeechRec();
  rec.lang = 'en-IN';
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  state.recognition = rec;
  state.listening = true;
  els.voiceCmdBtn.setAttribute('aria-pressed', 'true');
  els.voiceCmdBtn.textContent = 'Listening...';

  rec.onresult = (event) => {
    const transcript = event.results?.[0]?.[0]?.transcript || '';
    if (transcript) processVoiceTranscript(transcript);
  };
  rec.onerror = () => {
    setAlertBanner('Voice command timed out — tap Voice Command again', 'ahead');
  };
  rec.onend = () => {
    state.listening = false;
    els.voiceCmdBtn.setAttribute('aria-pressed', 'false');
    els.voiceCmdBtn.textContent = 'Voice Command';
  };
  rec.start();
}

function toggleMute() {
  audio.ensureContext();
  audio.muted = !audio.muted;
  els.muteBtn.setAttribute('aria-pressed', String(audio.muted));
  els.muteBtn.textContent = audio.muted ? 'Unmute Alerts' : 'Mute Alerts';
  setAlertBanner(audio.muted ? 'Continuous Alerts Muted' : 'Continuous Alerts Active', 'ahead');
  audio.playEarcon(audio.muted ? 'mute' : 'unmute', 0, true);
}

/* ============================================================================
 * Event Listeners & Initialization
 * ============================================================================ */
function wireEvents() {
  els.startStopBtn.addEventListener('click', () => {
    if (state.running) {
      stopAssistant();
    } else {
      startAssistant();
    }
  });

  els.describeBtn.addEventListener('click', handleDescribeNow);
  els.voiceCmdBtn.addEventListener('click', toggleVoiceCommand);
  els.muteBtn.addEventListener('click', toggleMute);
  els.readGeminiBtn.addEventListener('click', handleGeminiRead);
  els.gpsBtn.addEventListener('click', handleWhereAmI);
  els.sosBtn.addEventListener('click', handleSos);

  els.testEspAlertBtn.addEventListener('click', async () => {
    const ok = await triggerEspAlert('normal');
    setAlertBanner(
      ok ? 'Triggered glasses speaker beep (/alert)' : 'Could not reach ESP32-CAM /alert',
      ok ? 'ahead' : 'close'
    );
  });

  document.querySelectorAll('.sim-trigger').forEach((btn) => {
    btn.addEventListener('click', async () => {
      audio.ensureContext();
      await audio.preloadAll();
      const key = btn.dataset.sim;
      if (key === 'clear') {
        await audio.describeScene([]);
        setAlertBanner('[SIM] Path Clear (clear.mp3)', 'ahead');
      } else {
        await audio.triggerAlert(key, {
          bypassCooldown: true,
          urgency: key === 'close' ? 'close' : 'ahead',
          interrupt: true,
          isManual: true
        });
        setAlertBanner(`[SIM] ${key.toUpperCase()} (${key}.mp3)`, key === 'close' ? 'close' : 'ahead');
      }
    });
  });

  [els.toggleStereo, els.toggleDirection, els.toggleEspBeep, els.toggleEnglishTts].forEach((el) => {
    el.addEventListener('change', syncAudioSwitches);
  });

  els.openSettingsBtn.addEventListener('click', () => {
    applySettingsToUi();
    els.settingsDialog.showModal();
  });

  els.settingsDialog.addEventListener('close', () => {
    if (els.settingsDialog.returnValue !== 'save') return;
    const prevSource = state.settings.source;
    state.settings.source = els.cfgSource.value;
    state.settings.espUrl = normalizeBaseUrl(els.cfgEspUrl.value) || defaultSettings.espUrl;
    state.settings.intervalMs = Math.max(100, Number(els.cfgInterval.value) || 200);
    const modelChanged = state.settings.modelBase !== els.cfgModel.value;
    state.settings.modelBase = els.cfgModel.value;
    state.settings.sosPhone = els.cfgSosPhone.value.trim();
    state.settings.sosChannel = els.cfgSosChannel.value;
    state.settings.geminiKey = els.cfgGeminiKey.value.trim();
    saveSettings(state.settings);

    if (prevSource !== state.settings.source && state.settings.source !== 'phone') {
      stopPhoneCamera();
    }
    setAlertBanner(modelChanged ? 'Settings saved — reload the page to switch model' : 'Settings saved', 'ahead');
  });
}

async function boot() {
  applySettingsToUi();
  wireEvents();
  await loadMappings();

  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  // Begin loading TF.js model in background right away
  initModel();
}

boot();

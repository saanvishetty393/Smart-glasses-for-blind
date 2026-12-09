/*
 * Smart Glasses for the Visually Impaired — ESP32-CAM Firmware
 *
 * Hardware (AI-Thinker ESP32-CAM, NO microSD inserted):
 *   - Camera: OV2640 (AI-Thinker pinout)
 *   - GPS Module (e.g. NEO-6M):
 *       GPS TX -> ESP32-CAM GPIO 14 (RX1)
 *       GPS RX -> ESP32-CAM GPIO 15 (TX1)
 *   - Speaker / Buzzer Module:
 *       Signal -> ESP32-CAM GPIO 13
 *       (If using DFPlayer Mini: DFPlayer RX -> GPIO 13 via 1k resistor.
 *        Leave DFPlayer TX UNCONNECTED - GPIO 2 is a boot pin and a HIGH
 *        signal on it blocks uploading.)
 *   - Power:
 *       Lithium cell -> Charger -> Slider Switch -> 5V Boost -> ESP32-CAM 5V & GND
 *
 * Endpoints (all include Access-Control-Allow-Origin: *):
 *   - http://<esp-ip>/          : Quick status & endpoint index
 *   - http://<esp-ip>/capture   : Single JPEG snapshot (used by Phone AI App)
 *   - http://<esp-ip>/gps       : JSON GPS coordinates (live, cached, or indoor fallback)
 *   - http://<esp-ip>/alert     : Trigger speaker alert (?level=urgent|normal|startup|sos)
 *   - http://<esp-ip>/status    : Device health, RSSI, camera & GPS status JSON
 *   - http://<esp-ip>:81/stream : Live MJPEG video stream for demo viewing
 *
 * Arduino IDE Settings:
 *   - Board: AI Thinker ESP32-CAM
 *   - Partition Scheme: Huge APP (3MB No OTA/1MB SPIFFS)
 *   - Required Library: TinyGPSPlus (by Mikal Hart)
 */

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <HardwareSerial.h>
#include <TinyGPSPlus.h>

// ============================================================================
// 1. USER CONFIGURATION — UPDATE BEFORE FLASHING
// ============================================================================
const char* WIFI_SSID     = "Pratham's A17";
const char* WIFI_PASSWORD = "LeBhikariBKL";
const char* MDNS_HOST     = "smartglasses";  // Reachable at http://smartglasses.local

// Speaker mode: uncomment EXACTLY ONE option matching your speaker module
// NOTE: avoid SPEAKER_MODE_TONE - tone() uses the same LEDC timer as the
// camera clock on many ESP32 core versions and can freeze/corrupt the camera.
// #define SPEAKER_MODE_TONE      1  // Passive speaker / piezo on GPIO 13 (uses tone) - NOT recommended
// #define SPEAKER_MODE_ACTIVE 1  // Active 3.3V/5V buzzer module on GPIO 13 (digital HIGH/LOW)
#define SPEAKER_MODE_DFPLAYER 1 // DFPlayer Mini: GPIO 13 -> 1k -> DFPlayer RX (voice clips)

// Indoor GPS fallback (used only when satellites == 0 and no prior fix exists)
const double FALLBACK_LAT = 12.914100;
const double FALLBACK_LON = 74.856000;
const char*  FALLBACK_LABEL = "Venue / Mangaluru Fallback";

// ============================================================================
// 2. PIN DEFINITIONS (AI-Thinker ESP32-CAM)
// ============================================================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define GPS_RX_PIN        14
#define GPS_TX_PIN        15
#define SPEAKER_PIN       13
#define DFPLAYER_RX_PIN   -1   // not used (we only send commands to the DFPlayer)

// ============================================================================
// 3. GLOBALS
// ============================================================================
WebServer server(80);
httpd_handle_t stream_httpd = NULL;

HardwareSerial gpsSerial(1);
TinyGPSPlus gps;

#ifdef SPEAKER_MODE_DFPLAYER
HardwareSerial dfSerial(2);
#endif

bool cameraOk = false;
double lastValidLat = FALLBACK_LAT;
double lastValidLon = FALLBACK_LON;
bool hasCachedFix = false;
unsigned long lastFixMillis = 0;

// Non-blocking speaker pattern state
struct ToneStep {
  uint16_t freq;
  uint16_t durationMs;
  uint16_t gapMs;
};

ToneStep activePattern[6];
uint8_t patternLen = 0;
uint8_t patternIdx = 0;
bool patternInGap = false;
unsigned long patternStepStart = 0;

// ============================================================================
// 4. SPEAKER / ALERT HELPERS
// ============================================================================
#ifdef SPEAKER_MODE_DFPLAYER
void dfSendCommand(uint8_t cmd, uint16_t param) {
  uint8_t buf[10] = {
    0x7E, 0xFF, 0x06, cmd, 0x00,
    (uint8_t)(param >> 8), (uint8_t)(param & 0xFF),
    0x00, 0x00, 0xEF
  };
  uint16_t sum = 0;
  for (int i = 1; i <= 6; i++) sum += buf[i];
  uint16_t checksum = 0xFFFF - sum + 1;
  buf[7] = (uint8_t)(checksum >> 8);
  buf[8] = (uint8_t)(checksum & 0xFF);
  dfSerial.write(buf, 10);
}
#endif

void speakerOff() {
#if defined(SPEAKER_MODE_TONE)
  noTone(SPEAKER_PIN);
#elif defined(SPEAKER_MODE_ACTIVE)
  digitalWrite(SPEAKER_PIN, LOW);
#endif
}

void speakerOn(uint16_t freq) {
#if defined(SPEAKER_MODE_TONE)
  if (freq > 0) {
    tone(SPEAKER_PIN, freq);
  } else {
    noTone(SPEAKER_PIN);
  }
#elif defined(SPEAKER_MODE_ACTIVE)
  digitalWrite(SPEAKER_PIN, freq > 0 ? HIGH : LOW);
#endif
}

void startSpeakerPattern(const ToneStep* steps, uint8_t count) {
  if (count > 6) count = 6;
  for (uint8_t i = 0; i < count; i++) {
    activePattern[i] = steps[i];
  }
  patternLen = count;
  patternIdx = 0;
  patternInGap = false;
  patternStepStart = millis();
  if (patternLen > 0) {
    speakerOn(activePattern[0].freq);
  }
}

void updateSpeakerPattern() {
  if (patternLen == 0 || patternIdx >= patternLen) {
    return;
  }
  unsigned long now = millis();
  const ToneStep& step = activePattern[patternIdx];
  if (!patternInGap) {
    if (now - patternStepStart >= step.durationMs) {
      speakerOff();
      if (step.gapMs > 0) {
        patternInGap = true;
        patternStepStart = now;
      } else {
        patternIdx++;
        if (patternIdx < patternLen) {
          patternStepStart = now;
          speakerOn(activePattern[patternIdx].freq);
        } else {
          patternLen = 0;
        }
      }
    }
  } else {
    if (now - patternStepStart >= step.gapMs) {
      patternInGap = false;
      patternIdx++;
      if (patternIdx < patternLen) {
        patternStepStart = now;
        speakerOn(activePattern[patternIdx].freq);
      } else {
        patternLen = 0;
      }
    }
  }
}

void triggerAlert(const String& level, int dfTrack = 1) {
#ifdef SPEAKER_MODE_DFPLAYER
  dfSendCommand(0x03, (uint16_t)dfTrack);
  return;
#endif
  if (level == "urgent") {
    const ToneStep steps[] = {
      {2400, 110, 65},
      {2400, 110, 65},
      {2800, 160, 0}
    };
    startSpeakerPattern(steps, 3);
  } else if (level == "sos") {
    const ToneStep steps[] = {
      {2600, 120, 70},
      {2600, 120, 70},
      {2600, 320, 70},
      {2600, 120, 70},
      {2600, 120, 0}
    };
    startSpeakerPattern(steps, 5);
  } else if (level == "startup") {
    const ToneStep steps[] = {
      {1200, 90, 50},
      {1800, 120, 0}
    };
    startSpeakerPattern(steps, 2);
  } else {
    const ToneStep steps[] = {
      {1600, 120, 0}
    };
    startSpeakerPattern(steps, 1);
  }
}

// ============================================================================
// 5. GPS POLLING
// ============================================================================
void pollGps() {
  while (gpsSerial.available() > 0) {
    gps.encode(gpsSerial.read());
  }
  if (gps.location.isValid() && gps.location.age() < 5000 &&
      !(gps.location.lat() == 0.0 && gps.location.lng() == 0.0)) {
    lastValidLat = gps.location.lat();
    lastValidLon = gps.location.lng();
    hasCachedFix = true;
    lastFixMillis = millis();
  }
}

// ============================================================================
// 6. CORS & HTTP ENDPOINTS (PORT 80)
// ============================================================================
void sendCorsHeaders() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "Content-Type");
  server.sendHeader("Cache-Control", "no-store, no-cache, must-revalidate");
}

void handleOptions() {
  sendCorsHeaders();
  server.send(204, "text/plain", "");
}

void handleRoot() {
  sendCorsHeaders();
  String ip = WiFi.localIP().toString();
  String html =
    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>Smart Glasses ESP32-CAM</title></head><body style='font-family:sans-serif;padding:16px'>"
    "<h1>Smart Glasses ESP32-CAM Online</h1>"
    "<p>IP: <code>" + ip + "</code></p>"
    "<ul>"
    "<li><a href='/capture'>/capture</a> — JPEG Snapshot</li>"
    "<li><a href='http://" + ip + ":81/stream'>:81/stream</a> — Live MJPEG Stream</li>"
    "<li><a href='/gps'>/gps</a> — GPS JSON</li>"
    "<li><a href='/alert?level=normal'>/alert?level=normal</a> — Test Speaker</li>"
    "<li><a href='/status'>/status</a> — Device Status JSON</li>"
    "</ul></body></html>";
  server.send(200, "text/html", html);
}

void handleCapture() {
  sendCorsHeaders();
  if (!cameraOk) {
    server.send(503, "application/json", "{\"error\":\"camera_not_ready\"}");
    return;
  }

  // Discard one buffered frame so the returned snapshot is fresh
  camera_fb_t* stale = esp_camera_fb_get();
  if (stale) {
    esp_camera_fb_return(stale);
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    server.send(500, "application/json", "{\"error\":\"capture_failed\"}");
    return;
  }

  WiFiClient client = server.client();
  server.setContentLength(fb->len);
  server.send(200, "image/jpeg", "");
  client.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
}

void handleGps() {
  pollGps();
  sendCorsHeaders();

  bool isLive = gps.location.isValid() && gps.location.age() < 5000 && gps.satellites.value() > 0;
  double lat = isLive ? gps.location.lat() : (hasCachedFix ? lastValidLat : FALLBACK_LAT);
  double lon = isLive ? gps.location.lng() : (hasCachedFix ? lastValidLon : FALLBACK_LON);
  const char* source = isLive ? "live" : (hasCachedFix ? "cached" : "fallback");

  char json[360];
  snprintf(
    json,
    sizeof(json),
    "{\"lat\":%.6f,\"lon\":%.6f,\"satellites\":%lu,\"hdop\":%.2f,"
    "\"source\":\"%s\",\"label\":\"%s\",\"fix_age_ms\":%lu,"
    "\"maps_url\":\"https://maps.google.com/?q=%.6f,%.6f\"}",
    lat,
    lon,
    (unsigned long)gps.satellites.value(),
    gps.hdop.isValid() ? gps.hdop.hdop() : 99.99,
    source,
    isLive ? "Live GPS Fix" : (hasCachedFix ? "Cached Last Fix" : FALLBACK_LABEL),
    hasCachedFix ? (millis() - lastFixMillis) : 0UL,
    lat,
    lon
  );
  server.send(200, "application/json", json);
}

void handleAlert() {
  sendCorsHeaders();
  String level = server.hasArg("level") ? server.arg("level") : "normal";
  int track = server.hasArg("track") ? server.arg("track").toInt() : 1;
  triggerAlert(level, track);

  String json = "{\"ok\":true,\"level\":\"" + level + "\"}";
  server.send(200, "application/json", json);
}

void handleStatus() {
  pollGps();
  sendCorsHeaders();

  bool isLive = gps.location.isValid() && gps.location.age() < 5000 && gps.satellites.value() > 0;
  const char* source = isLive ? "live" : (hasCachedFix ? "cached" : "fallback");

  char json[280];
  snprintf(
    json,
    sizeof(json),
    "{\"device\":\"esp32-cam-smart-glasses\",\"ip\":\"%s\",\"rssi\":%d,"
    "\"uptime_ms\":%lu,\"camera_ok\":%s,\"gps_satellites\":%lu,\"gps_source\":\"%s\"}",
    WiFi.localIP().toString().c_str(),
    WiFi.RSSI(),
    millis(),
    cameraOk ? "true" : "false",
    (unsigned long)gps.satellites.value(),
    source
  );
  server.send(200, "application/json", json);
}

// ============================================================================
// 7. MJPEG STREAM SERVER (PORT 81)
// ============================================================================
#define PART_BOUNDARY "123456789000000000000987654321"
static const char* _STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* _STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char* _STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t stream_handler(httpd_req_t* req) {
  camera_fb_t* fb = NULL;
  esp_err_t res = ESP_OK;
  char part_buf[64];

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  res = httpd_resp_set_type(req, _STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  while (true) {
    // GPS and speaker are handled only in loop() to avoid two tasks
    // touching the same serial port / state at the same time.
    fb = esp_camera_fb_get();
    if (!fb) {
      res = ESP_FAIL;
    } else {
      size_t hlen = snprintf(part_buf, sizeof(part_buf), _STREAM_PART, fb->len);
      res = httpd_resp_send_chunk(req, _STREAM_BOUNDARY, strlen(_STREAM_BOUNDARY));
      if (res == ESP_OK) res = httpd_resp_send_chunk(req, part_buf, hlen);
      if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
      esp_camera_fb_return(fb);
      fb = NULL;
    }
    if (res != ESP_OK) break;
    delay(40);
  }
  return res;
}

void startStreamServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 81;
  config.ctrl_port = 32769;

  httpd_uri_t stream_uri = {
    .uri       = "/stream",
    .method    = HTTP_GET,
    .handler   = stream_handler,
    .user_ctx  = NULL
  };

  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
  }
}

// ============================================================================
// 8. CAMERA INIT
// ============================================================================
bool initCamera() {
  camera_config_t config = {};   // zero every field (avoids random values in unset fields)
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    config.frame_size = FRAMESIZE_VGA; // 640x480: fast + accurate for AI
    config.jpeg_quality = 14;
    config.fb_count = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_LATEST;
  } else {
    config.frame_size = FRAMESIZE_QVGA; // 320x240 fallback
    config.jpeg_quality = 16;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERR] Camera init failed: 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    // Tuned for AI detection while walking: brightness +1 washed the picture
    // out, and long auto-exposure caused motion blur. Prefer sensor gain over
    // exposure time (higher gain ceiling, AE bias -1) for sharper frames.
    s->set_brightness(s, 0);
    s->set_contrast(s, 1);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 0);           // no night-mode long exposures
    s->set_ae_level(s, -1);      // slightly shorter exposure -> less blur/glare
    s->set_gain_ctrl(s, 1);
    s->set_gainceiling(s, GAINCEILING_16X);
    s->set_lenc(s, 1);           // lens shading correction
    s->set_bpc(s, 1);
    s->set_wpc(s, 1);
    s->set_dcw(s, 1);
  }
  return true;
}

// ============================================================================
// 9. SETUP & LOOP
// ============================================================================
void setup() {
  Serial.begin(115200);
  Serial.println("\n[BOOT] Smart Glasses ESP32-CAM starting...");

#ifdef SPEAKER_MODE_DFPLAYER
  dfSerial.begin(9600, SERIAL_8N1, DFPLAYER_RX_PIN, SPEAKER_PIN);
  delay(1500);             // DFPlayer needs ~1-1.5 s to start after power-on
  dfSendCommand(0x06, 26); // Set volume 26/30
#else
  pinMode(SPEAKER_PIN, OUTPUT);
  speakerOff();
#endif

  gpsSerial.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);

  cameraOk = initCamera();
  Serial.println(cameraOk ? "[OK] Camera initialized" : "[WARN] Camera unavailable");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.printf("[WIFI] Connecting to %s", WIFI_SSID);

  unsigned long wifiStart = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
    pollGps();
    if (millis() - wifiStart > 25000) {
      Serial.println("\n[WIFI] Still connecting — retrying...");
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      wifiStart = millis();
    }
  }

  Serial.printf("\n[WIFI] Connected! IP: %s\n", WiFi.localIP().toString().c_str());

  if (MDNS.begin(MDNS_HOST)) {
    Serial.printf("[MDNS] http://%s.local\n", MDNS_HOST);
  }

  server.on("/", HTTP_GET, handleRoot);
  server.on("/capture", HTTP_GET, handleCapture);
  server.on("/gps", HTTP_GET, handleGps);
  server.on("/alert", HTTP_GET, handleAlert);
  server.on("/status", HTTP_GET, handleStatus);
  server.onNotFound([]() {
    if (server.method() == HTTP_OPTIONS) {
      handleOptions();
    } else {
      sendCorsHeaders();
      server.send(404, "application/json", "{\"error\":\"not_found\"}");
    }
  });
  server.begin();

  if (cameraOk) {
    startStreamServer();
  }

  triggerAlert("startup");
  Serial.println("[READY] Endpoints: /capture, /gps, /alert, /status, :81/stream");
}

void loop() {
  server.handleClient();
  pollGps();
  updateSpeakerPattern();

  // Auto-reconnect if phone hotspot temporarily drops
  if (WiFi.status() != WL_CONNECTED) {
    static unsigned long lastReconnectAttempt = 0;
    if (millis() - lastReconnectAttempt > 5000) {
      lastReconnectAttempt = millis();
      WiFi.reconnect();
    }
  }
}

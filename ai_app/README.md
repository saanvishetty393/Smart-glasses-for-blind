# Smart Glasses AI App (`ai_app`)

Complete hardware firmware + mobile PWA companion app built around your exact component kit and your existing Kannada/SFX simulation audio clips.

## Folder Contents

- [esp32_cam_firmware.ino](file:///home/zig/Documents/com_pro/ai_app/esp32_cam_firmware/esp32_cam_firmware.ino) — AI-Thinker ESP32-CAM Arduino sketch serving `/capture`, `/gps`, `/alert`, `/status`, and `:81/stream` with CORS enabled.
- [webapp/](file:///home/zig/Documents/com_pro/ai_app/webapp) — Mobile-first PWA companion app (`index.html`, `styles.css`, `app.js`, `sw.js`, `manifest.webmanifest`) using TensorFlow.js `coco-ssd`, Web Audio stereo panning, Web Speech API voice commands, optional Gemini Vision reading, and GPS SOS sharing.
- [webapp/assets/](file:///home/zig/Documents/com_pro/ai_app/webapp/assets) & [webapp/mappings.json](file:///home/zig/Documents/com_pro/ai_app/webapp/mappings.json) — Reused directly from your simulation (`assets/kn/`, `assets/sfx/`, `assets/tulu/`).
- [serve.py](file:///home/zig/Documents/com_pro/ai_app/serve.py) — Local HTTP server for mobile Chrome over your phone hotspot.

---

## 1. Hardware Wiring (Wearable Glasses)

> **Important:** Do **not** insert a microSD card into the ESP32-CAM—this keeps `GPIO 14`, `GPIO 15`, `GPIO 13`, and `GPIO 2` free. Also avoid `GPIO 4` (bright flash LED) and do not pull `GPIO 12` high during boot.

| Component | Pin | Connects To (ESP32-CAM) | Notes |
| --- | --- | --- | --- |
| **Lithium Cell + Charger + Slider Switch** | `OUT+` → Switch → **5V Boost** | `5V` | Use a 5V boost output/MT3608 so Wi-Fi spikes don't cause brownouts |
| **Power Ground** | `GND` | `GND` | Tie all grounds together (cell/charger, ESP32-CAM, GPS, speaker) |
| **GPS Module (NEO-6M)** | `VCC` | `3.3V` (or `5V` if 5V-rated) | Keep ceramic antenna facing skyward |
| **GPS Module (NEO-6M)** | `TX` | `GPIO 14` (`RX1`) | Reads NMEA sentences at 9600 baud |
| **GPS Module (NEO-6M)** | `RX` | `GPIO 15` (`TX1`) | Optional if only reading GPS |
| **Speaker / Buzzer Module** | `SIG / IN` | `GPIO 13` | Default `SPEAKER_MODE_TONE`; switch `#define` for active buzzer or DFPlayer |
| **DFPlayer Mini (only if used)** | `RX` / `TX` | `GPIO 13` (via 1 kΩ) / `GPIO 2` | Uncomment `SPEAKER_MODE_DFPLAYER` in `.ino` |

---

## 2. Flashing ESP32-CAM with Your Second ESP32

1. On the **Programmer ESP32**, jumper **`EN` → `GND`** (disables its MCU so only USB-to-Serial works).
2. Wire straight-through (**do not cross TX/RX**):
   - Programmer `TX` → ESP32-CAM `U0T` (`GPIO 1`)
   - Programmer `RX` → ESP32-CAM `U0R` (`GPIO 3`)
   - Programmer `5V` → ESP32-CAM `5V`
   - Programmer `GND` → ESP32-CAM `GND`
3. Jumper ESP32-CAM **`GPIO 0` → `GND`** and press the ESP32-CAM **RST** button.
4. Open [esp32_cam_firmware.ino](file:///home/zig/Documents/com_pro/ai_app/esp32_cam_firmware/esp32_cam_firmware.ino) in Arduino IDE:
   - Edit `WIFI_SSID` and `WIFI_PASSWORD` to match your **phone's mobile hotspot**.
   - Install **TinyGPSPlus** from Library Manager.
   - Select **Board:** `AI Thinker ESP32-CAM` and **Partition Scheme:** `Huge APP (3MB No OTA/1MB SPIFFS)`.
   - Click **Upload**.
5. Remove the `GPIO 0` → `GND` jumper, disconnect the programmer ESP32, press **RST**, and note the printed IP address in Serial Monitor (e.g. `192.168.43.50`).

---

## 3. Running the Mobile AI App

1. Turn on your **phone hotspot** and connect both the **ESP32-CAM** and your **laptop** (for serving the page) to it.
2. Start the HTTP server on your laptop:
   ```bash
   cd /home/zig/Documents/com_pro/ai_app
   python3 serve.py
   ```
3. On your **phone Chrome browser**, open the printed `http://<laptop-ip>:8000/` URL over **HTTP** (not HTTPS, so local `http://<esp-ip>` calls are never blocked).
4. **Pre-cache for offline competition use:** Open the page once while the phone has internet so `sw.js` caches TensorFlow.js `coco-ssd` + all 16 MP3 clips offline.
5. Open **Settings**, enter your ESP32-CAM IP (e.g. `http://192.168.43.50`), SOS phone number, and optional Gemini API key, then tap **Start Assistant**.

### Voice Commands Supported
- **"Describe"** / **"What's ahead"** → Speaks top 1–2 obstacles + direction (or plays `clear_chime.mp3` + `clear.mp3`)
- **"Read"** / **"Sign"** → Uses Gemini Vision (when online + API key set) to read text/currency/doors/stairs
- **"Mute"** / **"Unmute"** → Pauses/resumes continuous alerts (`mute.mp3` / `unmute.mp3`)
- **"Where am I"** / **"Location"** → Speaks live/cached/fallback GPS status
- **"SOS"** / **"Help"** → Triggers glasses SOS beep and opens pre-filled WhatsApp/SMS Google Maps link

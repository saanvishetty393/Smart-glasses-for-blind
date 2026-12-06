# Smart Goggles Prototype (Kannada / Tulu Voice Guidance)

Laptop-friendly software prototype for visually impaired navigation with real-time YOLOv8 detection, real Kannada voice alerts (integrated from `Smart-glasses-for-blind/audio/`), directional guidance (`Left` / `Center` / `Right` + stereo panning), proximity urgency, hazard priority ranking, anti-fatigue controls, and simulated triggers (`1`–`5`). Tulu is architected as drop-in bilingual support via `assets/tulu/` and `[L]`.

## Features

- **Real Kannada Voice Alerts:** Uses Person B's 9 Kannada `.mp3` clips in `assets/kn/` (`person`, `vehicle`, `obstacle`, `close`, `clear`, `stairs`, `door`, `left`, `right`), plus non-verbal UI/hazard earcon chimes in `assets/sfx/`.
- **Directional Spatial Guidance:** Splits the view into `LEFT` / `CENTER` / `RIGHT` zones, optionally speaks `left`/`right`, and pans audio toward the left/right ear in stereo headphones via `mpv`.
- **Proximity & Escalation:** Estimates `CLOSE` vs `AHEAD` from bounding-box size; moving from `AHEAD` to `CLOSE` escalates immediately with an urgent double-beep earcon and a shorter 2.5s cooldown.
- **Hazard Priority & Anti-Flicker:** Prioritizes safety-critical hazards (`vehicle` > `person` > `obstacle`) and filters 1-frame detection flickers.
- **Anti-Fatigue Controls:** `[M]` mutes/unmutes automatic alerts while keeping `[Space]` (**Describe Now**) and `[1]`–`[5]` instant.
- **Low-Light Warning:** Detects dark or obstructed camera frames and plays a low-light cue.
- **Laptop-Friendly HUD & Image Testing:** Clickable on-screen buttons + keyboard shortcuts, `[F]` camera mirror flip, `[S]` stereo toggle, `[D]` spoken direction toggle, image/video `--source` support, and fallback canvas mode if no camera is attached.

## Setup & Run (Linux)

1. Activate the project virtual environment (already set up in `.venv`):
   ```bash
   cd /home/zig/Documents/com_pro
   source .venv/bin/activate
   ```
   *(If setting up fresh on another machine: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`)*
2. Run with webcam:
   ```bash
   python3 main.py --flip      # --flip mirrors a laptop front webcam; omit for outward/rear camera
   ```
3. Useful testing flags:
   - `python3 main.py --source Smart-glasses-for-blind/test_imgs/blue-bus-moving-on-the-road-in-city-in-early-morning.jpg` — Test live YOLO + Kannada voice on a sample image.
   - `python3 main.py --no-detector` — Quick test of keys/mouse buttons + Kannada audio without loading YOLO.

## Controls (Keyboard or Click on Screen)

- `Space`: **Describe Now** — speaks top 1–2 detected objects + direction (or `Path Clear`)
- `M`: **Mute / Unmute** continuous alerts (anti-fatigue standby)
- `L`: Toggle language (`KN` / `TULU` once non-silent `assets/tulu/*.mp3` clips exist)
- `S`: Toggle stereo left/right audio panning (`ON` / `OFF`)
- `D`: Toggle spoken `left`/`right` direction clips (`ON` / `OFF`)
- `F`: Flip camera horizontally (for laptop webcam testing)
- `1`: Simulated **Obstacle Ahead** (`obstacle.mp3`)
- `2`: Simulated **Obstacle Close** (`close.mp3`)
- `3`: Simulated **Path Clear** (`clear.mp3`)
- `4`: Simulated **Stairs** (`stairs.mp3`)
- `5`: Simulated **Door** (`door.mp3`)
- `Q` / `Esc`: Quit

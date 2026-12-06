# Simulated World for Smart Goggles Demo

Interactive 2.5D first-person simulation where a visually impaired wearer walks through 6 real-world scenarios while testing the exact Smart Goggles YOLOv8 + Kannada audio + simulated ToF sensor pipeline.

## Scenarios Along the 128m Course

1. **Pedestrian (Left):** Real YOLOv8 detects `person` on the left → stereo-panned Kannada `person.mp3` + `left.mp3`.
2. **Approaching Vehicle:** Moving city bus + parked car → high-priority `vehicle.mp3` with `CLOSE!` escalation & urgent earcon.
3. **Sidewalk Barrier:** Obstacle ahead → simulated ultrasonic/ToF distance bar + `obstacle.mp3` / `close.mp3`.
4. **Door & Stairs:** Closed entrance door + staircase (classes absent from COCO YOLO) → demonstrates wearable ToF sensor triggers (`door.mp3`, `stairs.mp3`).
5. **Dark Corridor:** Ambient lighting dims → triggers Low-Light / Camera Visibility warning (`low_light_cue`).
6. **Open Courtyard:** Clear path (`clear.mp3`) → press `Space` (*Describe Now*) to verify.

## Run

```bash
cd /home/zig/Documents/com_pro
source .venv/bin/activate
python3 simulated_world/run_simulation.py
```

Start immediately in **Guided Auto-Walk Demo** mode (hands-free walkthrough):
```bash
python3 simulated_world/run_simulation.py --auto
```

Jump straight to a specific scenario (1–6):
```bash
python3 simulated_world/run_simulation.py --scenario 2
```

## Controls (Keyboard or Click Right Panel Buttons)

- `W` / `S` or `↑` / `↓`: Walk forward / backward
- `A` / `D` or `←` / `→`: Steer left / right
- `G`: Toggle **Guided Auto-Walk Demo**
- `Space`: **Describe Now** (speaks top hazards or `Path Clear`)
- `M`: **Mute / Unmute** auto-alerts
- `L`: Toggle language (`KN` / `TULU`)
- `P`: Toggle stereo left/right audio panning
- `V`: Toggle spoken `left` / `right` cues
- `N` / `B` or `1`–`6`: Jump to Next / Previous / Specific Scenario
- `R`: Reset course
- `Q` / `Esc`: Quit

"""Interactive 2.5D Simulated World runner testing the real Smart Goggles pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
ROOT_DIR = SIM_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from audio import AlertAudioManager
from main import (
    ASSETS_DIR,
    MAPPINGS_PATH,
    Detection,
    DetectionStabilizer,
    compute_urgency,
    compute_zone_and_pan,
    display_available,
    draw_translucent_rect,
    load_config,
    rank_detections,
)
from simulated_world.world_engine import (
    PANEL_W,
    SCENARIOS,
    TOTAL_H,
    TOTAL_W,
    VIEW_H,
    VIEW_W,
    SimulatedWorld,
)


@dataclass(frozen=True)
class SimButton:
    action: str
    label: str
    rect: tuple[int, int, int, int]
    active: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Smart Goggles prototype inside a 2.5D simulated world"
    )
    parser.add_argument(
        "--model",
        default=str(ROOT_DIR / "yolov8n.pt"),
        help="YOLO model path (default: ../yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.45,
        help="YOLO confidence threshold in simulated world (default: 0.45)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="YOLO inference image size (default: 416)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=4.5,
        help="Alert repeat cooldown in seconds (default: 4.5)",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Start immediately in Guided Auto-Walk Demo mode",
    )
    parser.add_argument(
        "--scenario",
        type=int,
        default=1,
        help="Starting scenario 1-6 (default: 1)",
    )
    parser.add_argument(
        "--no-detector",
        action="store_true",
        help="Run simulated sensors & world without loading YOLO",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening a GUI window (useful for automated checks)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Stop after this many seconds (0 = run until Q/Esc)",
    )
    return parser.parse_args()


def build_panel_buttons(world: SimulatedWorld, audio: AlertAudioManager) -> list[SimButton]:
    """Layout clickable controls on the right telemetry panel."""
    x0 = VIEW_W + 16
    pw = PANEL_W - 32
    buttons: list[SimButton] = []

    # Scenario quick-jump row (1..6)
    sc_now = world.current_scenario().index
    gap = 6
    bw6 = (pw - gap * 5) // 6
    y_sc = 320
    for idx in range(1, 7):
        bx = x0 + (idx - 1) * (bw6 + gap)
        buttons.append(
            SimButton(
                action=str(idx),
                label=f"S{idx}",
                rect=(bx, y_sc, bx + bw6, y_sc + 26),
                active=(idx == sc_now),
            )
        )

    # Action button rows
    rows = [
        [
            ("g", "Auto-Walk:ON" if world.auto_walk else "Auto-Walk [G]", world.auto_walk),
            (" ", "Describe [SPC]", False),
        ],
        [
            ("m", "Muted [M]" if audio.muted else "Mute [M]", audio.muted),
            ("p", f"Stereo:{'ON' if audio.spatial_enabled else 'OFF'} [P]", audio.spatial_enabled),
        ],
        [
            ("v", f"Dir:{'ON' if audio.speak_direction else 'OFF'} [V]", audio.speak_direction),
            ("l", f"Lang:{audio.lang.upper()} [L]", False),
        ],
        [
            ("b", "< Prev [B]", False),
            ("n", "Next [N] >", False),
        ],
        [
            ("r", "Reset [R]", False),
            ("q", "Quit [Q]", False),
        ],
    ]

    bw2 = (pw - 8) // 2
    y_start = 360
    for r_idx, pair in enumerate(rows):
        y1 = y_start + r_idx * 34
        for c_idx, (act, lbl, active) in enumerate(pair):
            bx = x0 + c_idx * (bw2 + 8)
            buttons.append(
                SimButton(action=act, label=lbl, rect=(bx, y1, bx + bw2, y1 + 28), active=active)
            )
    return buttons


def render_composite_frame(
    world: SimulatedWorld,
    pov_frame: np.ndarray,
    detections: list[Detection],
    audio: AlertAudioManager,
    nearest_dist: float | None,
    nearest_kind: str | None,
    low_light: bool,
    fps: float,
    buttons: list[SimButton],
) -> np.ndarray:
    """Combine the 2.5D POV view (left) and radar/telemetry panel (right)."""
    canvas = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)
    canvas[:, :VIEW_W] = pov_frame
    canvas[:, VIEW_W:] = (28, 32, 40)

    # 3-zone spatial guide lines on the POV camera view
    top_h = 84
    x_l = int(VIEW_W * 0.35)
    x_r = int(VIEW_W * 0.65)
    cv2.line(canvas, (x_l, top_h), (x_l, VIEW_H), (75, 85, 100), 1)
    cv2.line(canvas, (x_r, top_h), (x_r, VIEW_H), (75, 85, 100), 1)
    cv2.putText(canvas, "LEFT", (14, top_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 180, 200), 1)
    cv2.putText(canvas, "CENTER", (x_l + 12, top_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 180, 200), 1)
    cv2.putText(canvas, "RIGHT", (x_r + 12, top_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (165, 180, 200), 1)

    # YOLO bounding boxes
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        col = (45, 70, 245) if det.urgency == "close" else (0, 225, 135)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)
        tag = f"YOLO:{det.alert_key.upper()} [{det.zone.upper()}|{det.urgency.upper()}] {det.conf:.2f}"
        cv2.putText(canvas, tag, (max(8, x1), max(top_h + 36, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)

    # Top translucent HUD on POV
    draw_translucent_rect(canvas, (0, 0), (VIEW_W, top_h), (16, 18, 24), 0.78)
    mode_lbl = "MUTED" if audio.muted else ("AUTO-WALK" if world.auto_walk else "MANUAL")
    mode_col = (70, 145, 255) if audio.muted else (0, 230, 180)
    cv2.putText(
        canvas,
        f"SMART GOGGLES POV  |  LANG:{audio.lang.upper()}  |  {mode_lbl}  |  {fps:.0f} FPS",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        mode_col,
        2,
    )
    det_text = ", ".join(f"{d.alert_key}({d.zone})" for d in detections[:3]) or "None"
    cv2.putText(
        canvas,
        f"YOLO DETECTED: {det_text}   |   LAST ALERT: {audio.last_alert_text}",
        (14, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (235, 238, 242),
        1,
    )
    cv2.putText(
        canvas,
        f"Move: [W/A/S/D] or Arrows  |  Position: {world.player_z:.1f}m / 128m  |  {audio.last_status}",
        (14, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (180, 192, 208),
        1,
    )

    # Low-light banner
    if low_light:
        cv2.rectangle(canvas, (14, top_h + 28), (VIEW_W - 14, top_h + 62), (25, 85, 210), -1)
        cv2.putText(
            canvas,
            "LOW LIGHT DETECTED - CAMERA VISIBILITY REDUCED",
            (26, top_h + 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

    # Right panel: Scenario header + Radar + Ultrasonic bar + Buttons
    px = VIEW_W + 16
    cv2.line(canvas, (VIEW_W, 0), (VIEW_W, TOTAL_H), (65, 75, 95), 2)
    sc = world.current_scenario()
    cv2.putText(canvas, "SIMULATED WORLD", (px, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 225, 190), 2)
    cv2.putText(canvas, sc.name, (px, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 248), 1)
    cv2.putText(canvas, sc.description[:44], (px, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 188, 205), 1)

    # Top-down radar mini-map
    radar = world.render_radar_minimap(width=PANEL_W - 32, height=175)
    canvas[80:255, px : px + (PANEL_W - 32)] = radar

    # Simulated Ultrasonic / ToF Distance Bar
    bar_y = 266
    bar_w = PANEL_W - 32
    cv2.putText(canvas, "ToF / ULTRASONIC SENSOR [SIMULATED]", (px, bar_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1)
    cv2.rectangle(canvas, (px, bar_y + 8), (px + bar_w, bar_y + 28), (44, 48, 58), -1)
    if nearest_dist is not None:
        fill_ratio = max(0.05, min(1.0, 1.0 - (nearest_dist - 0.5) / 7.0))
        bar_col = (45, 70, 245) if nearest_dist < 1.5 else ((0, 185, 245) if nearest_dist < 3.2 else (0, 215, 130))
        cv2.rectangle(canvas, (px, bar_y + 8), (px + int(bar_w * fill_ratio), bar_y + 28), bar_col, -1)
        dist_lbl = f"{nearest_dist:.1f}m ({nearest_kind})"
    else:
        dist_lbl = "> 7.5m (CLEAR)"
    cv2.rectangle(canvas, (px, bar_y + 8), (px + bar_w, bar_y + 28), (90, 100, 120), 1)
    cv2.putText(canvas, dist_lbl, (px + 8, bar_y + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1)

    cv2.putText(canvas, "Jump Scenario:", (px, 312), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (175, 185, 200), 1)

    for btn in buttons:
        x1, y1, x2, y2 = btn.rect
        bg = (35, 120, 180) if btn.active else (48, 54, 66)
        border = (110, 195, 255) if btn.active else (90, 100, 120)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bg, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border, 1)
        cv2.putText(canvas, btn.label, (x1 + 6, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 244, 248), 1)

    cv2.putText(
        canvas,
        "Keys: W/S Walk | A/D Steer | 1-6 Jump",
        (px, TOTAL_H - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (160, 172, 190),
        1,
    )
    return canvas


def run_world() -> int:
    args = parse_args()

    model = None
    if not args.no_detector:
        from ultralytics import YOLO

        model_path = Path(args.model)
        if not model_path.exists() and (ROOT_DIR / args.model).exists():
            model_path = ROOT_DIR / args.model
        print(f"Loading YOLO model '{model_path}'...")
        model = YOLO(str(model_path))
        model.predict(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8), imgsz=args.imgsz, verbose=False)

    target_objects, priorities, (close_area_ratio, close_height_ratio) = load_config(MAPPINGS_PATH)
    audio = AlertAudioManager(ASSETS_DIR, default_lang="kn", cooldown_seconds=args.cooldown)
    stabilizer = DetectionStabilizer(confirm_frames=2, window_seconds=1.5)

    world = SimulatedWorld()
    world.jump_to_scenario(args.scenario)
    world.auto_walk = args.auto

    headless = args.headless or not display_available()
    if headless:
        print("[INFO] Running simulated world in headless mode.")

    clicked_actions: list[str] = []
    buttons_ref: list[SimButton] = []

    def on_mouse(event: int, mx: int, my: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for btn in buttons_ref:
            x1, y1, x2, y2 = btn.rect
            if x1 <= mx <= x2 and y1 <= my <= y2:
                clicked_actions.append(btn.action)
                break

    window_name = "Smart Goggles - 2.5D Simulated World"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, on_mouse)

    audio.play_earcon("startup")

    started_at = time.monotonic()
    prev_time = started_at
    fps = 0.0
    dark_frames = 0
    low_light = False
    last_low_light_alert = 0.0
    last_scenario_idx = world.current_scenario().index

    try:
        while True:
            now = time.monotonic()
            if args.duration > 0 and now - started_at >= args.duration:
                break

            dt = min(0.15, max(0.01, now - prev_time))
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_time = now

            pov_frame = world.render_camera_frame()

            # 1. Low-light check on rendered POV frame
            mean_luma = float(cv2.cvtColor(pov_frame, cv2.COLOR_BGR2GRAY).mean())
            dark_frames = dark_frames + 1 if mean_luma < 28.0 else 0
            low_light = dark_frames >= 8
            if low_light and not audio.muted and now - last_low_light_alert >= 10.0:
                last_low_light_alert = now
                audio.last_alert_text = "LOW LIGHT"
                audio.last_status = "Low light detected in tunnel"
                audio.play_earcon("low_light_cue")

            # 2. Real YOLOv8 inference on the simulated camera POV
            detections: list[Detection] = []
            if model is not None:
                results = model.predict(pov_frame, conf=args.conf, imgsz=args.imgsz, verbose=False)
                for res in results:
                    names = res.names
                    for box in res.boxes:
                        raw_label = names[int(box.cls[0])]
                        alert_key = target_objects.get(raw_label)
                        if alert_key is None:
                            continue
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        zone, pan = compute_zone_and_pan(x1, x2, VIEW_W)
                        urgency, area_ratio = compute_urgency(
                            x1,
                            y1,
                            x2,
                            y2,
                            VIEW_W,
                            VIEW_H,
                            close_area_ratio=close_area_ratio,
                            close_height_ratio=close_height_ratio,
                        )
                        detections.append(
                            Detection(
                                alert_key=alert_key,
                                raw_label=raw_label,
                                conf=conf,
                                bbox=(x1, y1, x2, y2),
                                zone=zone,
                                pan=pan,
                                urgency=urgency,
                                area_ratio=area_ratio,
                                priority=priorities.get(alert_key, 30),
                            )
                        )

            ranked = rank_detections(detections, priorities)
            yolo_triggered = False
            for det in ranked:
                if stabilizer.is_confirmed(det, now=now):
                    yolo_triggered = audio.trigger(
                        det.alert_key,
                        pan=det.pan,
                        zone=det.zone,
                        urgency=det.urgency,
                        include_direction=True,
                    )
                    break

            # 3. Simulated ToF / Ultrasonic Sensor Fusion (handles stairs/door/barrier & close range)
            nearest_dist, nearest_ent = world.measure_ultrasonic()
            if not yolo_triggered and nearest_ent is not None and nearest_dist is not None:
                lat_offset = nearest_ent.x - world.player_x
                sensor_pan = max(-1.0, min(1.0, lat_offset / 1.5))
                sensor_zone = "left" if lat_offset < -0.45 else ("right" if lat_offset > 0.45 else "center")

                # Trigger sensor for classes absent from COCO (stairs/door/obstacle) or very close hazards
                if nearest_ent.kind in ("stairs", "door", "obstacle") and nearest_dist <= 3.6:
                    urg = "close" if nearest_dist <= 1.5 else "ahead"
                    alert_name = "close" if (nearest_ent.kind == "obstacle" and urg == "close") else nearest_ent.kind
                    audio.trigger(
                        alert_name,
                        pan=sensor_pan,
                        zone=sensor_zone,
                        urgency=urg,
                        include_direction=True,
                    )
                elif nearest_dist <= 1.35 and not ranked:
                    audio.trigger("close", pan=sensor_pan, zone=sensor_zone, urgency="close")

            # Announce clear path once upon entering Scenario 6 (Open Courtyard)
            sc_now = world.current_scenario()
            if sc_now.index == 6 and last_scenario_idx != 6 and not ranked and nearest_ent is None:
                audio.trigger("clear", bypass_cooldown=True)
            last_scenario_idx = sc_now.index

            move_fwd = 0.0
            move_lat = 0.0

            if not headless:
                buttons_ref = build_panel_buttons(world, audio)
                composite = render_composite_frame(
                    world,
                    pov_frame,
                    ranked,
                    audio,
                    nearest_dist,
                    nearest_ent.kind if nearest_ent else None,
                    low_light,
                    fps,
                    buttons_ref,
                )
                cv2.imshow(window_name, composite)
                key_ex = cv2.waitKeyEx(25)
            else:
                key_ex = -1
                time.sleep(0.03)

            actions: list[str] = []
            if clicked_actions:
                actions.extend(clicked_actions)
                clicked_actions.clear()

            if key_ex != -1:
                low_key = key_ex & 0xFF
                if key_ex in (65362, 2490368, ord("w"), ord("W")):
                    move_fwd = 1.0
                elif key_ex in (65364, 2621440, ord("s"), ord("S")):
                    move_fwd = -1.0
                elif key_ex in (65361, 2424832, ord("a"), ord("A")):
                    move_lat = -1.0
                elif key_ex in (65363, 2555904, ord("d"), ord("D")):
                    move_lat = 1.0
                elif low_key in (ord("q"), 27):
                    actions.append("q")
                elif low_key != 255:
                    actions.append(chr(low_key).lower())

            should_quit = False
            for act in actions:
                if act == "q":
                    should_quit = True
                    break
                if act == " ":
                    items = [(d.alert_key, d.zone, d.urgency, d.pan) for d in ranked[:2]]
                    if not items and nearest_ent is not None and nearest_dist is not None and nearest_dist <= 4.5:
                        lat = nearest_ent.x - world.player_x
                        s_zone = "left" if lat < -0.45 else ("right" if lat > 0.45 else "center")
                        s_urg = "close" if nearest_dist <= 1.5 else "ahead"
                        items = [(nearest_ent.kind, s_zone, s_urg, max(-1.0, min(1.0, lat / 1.5)))]
                    audio.describe_scene(items)
                elif act == "g":
                    world.auto_walk = not world.auto_walk
                    audio.play_earcon("unmute" if world.auto_walk else "mute", interrupt=True)
                elif act == "m":
                    audio.toggle_mute()
                elif act == "l":
                    audio.toggle_language()
                elif act == "p":
                    audio.toggle_spatial()
                elif act == "v":
                    audio.toggle_speak_direction()
                elif act == "n":
                    world.jump_to_scenario(sc_now.index + 1)
                elif act == "b":
                    world.jump_to_scenario(sc_now.index - 1)
                elif act == "r":
                    world.reset()
                    audio.play_earcon("startup", interrupt=True)
                elif act in ("1", "2", "3", "4", "5", "6"):
                    world.jump_to_scenario(int(act))

            if should_quit:
                break

            world.step(dt, move_forward=move_fwd, move_lateral=move_lat)
    except KeyboardInterrupt:
        print("\n[INFO] Simulation stopped by user.")
    finally:
        audio.stop()
        if not headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run_world())

"""Person A core loop: webcam detection, spatial guidance, priority, and anti-fatigue UX."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from audio import AlertAudioManager

BASE_DIR = Path(__file__).resolve().parent
MAPPINGS_PATH = BASE_DIR / "mappings.json"
ASSETS_DIR = BASE_DIR / "assets"

# Simulated keyboard triggers (1-3: distance, 4-5: classes absent from COCO YOLO)
KEYS: dict[str, tuple[str, str]] = {
    "1": ("obstacle", "Obstacle Ahead"),
    "2": ("close", "Obstacle Close"),
    "3": ("clear", "Path Clear"),
    "4": ("stairs", "Stairs"),
    "5": ("door", "Door"),
}


@dataclass(frozen=True)
class Detection:
    alert_key: str
    raw_label: str
    conf: float
    bbox: tuple[int, int, int, int]
    zone: str
    pan: float
    urgency: str
    area_ratio: float
    priority: int


@dataclass(frozen=True)
class HudButton:
    key: str
    label: str
    rect: tuple[int, int, int, int]
    active: bool = False


def load_target_objects(mappings_path: Path) -> dict[str, str]:
    """Load COCO-label -> alert-key mapping from mappings.json."""
    target_objects, _, _ = load_config(mappings_path)
    return target_objects


def load_config(
    mappings_path: Path,
) -> tuple[dict[str, str], dict[str, int], tuple[float, float]]:
    """Load target objects, hazard priorities, and proximity thresholds."""
    with mappings_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    target_objects = {str(k): str(v) for k, v in data.get("target_objects", {}).items()}
    priorities = {str(k): int(v) for k, v in data.get("priorities", {}).items()}
    prox = data.get("proximity", {})
    close_area = float(prox.get("close_area_ratio", 0.22))
    close_height = float(prox.get("close_height_ratio", 0.65))
    return target_objects, priorities, (close_area, close_height)


def compute_zone_and_pan(x1: int, x2: int, frame_width: int) -> tuple[str, float]:
    """Return horizontal zone ('left'|'center'|'right') and stereo pan [-1.0, +1.0]."""
    w = max(1, frame_width)
    cx_norm = ((x1 + x2) / 2.0) / w
    pan = max(-1.0, min(1.0, (cx_norm - 0.5) * 2.0))
    if cx_norm < 0.35:
        return "left", pan
    if cx_norm > 0.65:
        return "right", pan
    return "center", 0.0 if abs(pan) < 0.25 else pan


def compute_urgency(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    frame_width: int,
    frame_height: int,
    close_area_ratio: float = 0.22,
    close_height_ratio: float = 0.65,
) -> tuple[str, float]:
    """Estimate obstacle urgency ('close' vs 'ahead') and bounding-box area ratio."""
    fw = max(1, frame_width)
    fh = max(1, frame_height)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    area_ratio = (bw * bh) / (fw * fh)
    height_ratio = bh / fh
    urgency = (
        "close"
        if area_ratio >= close_area_ratio or height_ratio >= close_height_ratio
        else "ahead"
    )
    return urgency, area_ratio


def rank_detections(
    detections: list[Detection],
    priorities: dict[str, int],
) -> list[Detection]:
    """Sort detections by close urgency, hazard priority, then visual prominence."""
    return sorted(
        detections,
        key=lambda d: (
            1 if d.urgency == "close" else 0,
            priorities.get(d.alert_key, d.priority),
            d.area_ratio * d.conf,
        ),
        reverse=True,
    )


class DetectionStabilizer:
    """Suppresses 1-frame detection flickers before triggering continuous audio."""

    def __init__(self, confirm_frames: int = 2, window_seconds: float = 1.5) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.window_seconds = window_seconds
        self._hits: dict[str, list[float]] = {}

    def is_confirmed(self, det: Detection, now: float | None = None) -> bool:
        if now is None:
            now = time.monotonic()
        # High-priority close hazards (e.g. vehicle/stairs) trigger immediately
        if det.urgency == "close" and det.priority >= 90:
            self._hits[det.alert_key] = [now]
            return True
        history = [
            ts for ts in self._hits.get(det.alert_key, []) if now - ts <= self.window_seconds
        ]
        history.append(now)
        self._hits[det.alert_key] = history
        return len(history) >= self.confirm_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart-glasses Kannada/Tulu voice guidance software prototype"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), video file path, or IP webcam URL",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model weights path/name (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.50,
        help="Minimum detection confidence threshold (default: 0.50)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="YOLO inference image size for smooth laptop FPS (default: 416)",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=5.0,
        help="Minimum seconds before repeating the same alert (default: 5.0)",
    )
    parser.add_argument(
        "--flip",
        action="store_true",
        help="Flip camera horizontally (useful for laptop front webcam testing)",
    )
    parser.add_argument(
        "--no-spatial",
        action="store_true",
        help="Disable left/right stereo audio panning",
    )
    parser.add_argument(
        "--no-speak-dir",
        action="store_true",
        help="Disable spoken left/right clips after continuous object alerts",
    )
    parser.add_argument(
        "--no-detector",
        action="store_true",
        help="Run webcam/canvas + simulated keys without loading YOLO (quick audio test)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without an OpenCV window (useful on servers/SSH sessions)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Stop after this many seconds (0 means run until Q/Ctrl-C)",
    )
    return parser.parse_args()


def display_available() -> bool:
    """Return whether the current X display can actually accept OpenCV windows."""
    if not os.environ.get("DISPLAY"):
        return False
    try:
        result = subprocess.run(
            ["xdpyinfo"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return False
    return result.returncode == 0


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def open_video_source(source_arg: str):
    import cv2

    if source_arg.isdigit():
        device_path = Path(f"/dev/video{int(source_arg)}")
        if not device_path.exists():
            return None, None
        return cv2.VideoCapture(int(source_arg)), None

    src_path = Path(source_arg)
    if src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(src_path))
        return None, img

    return cv2.VideoCapture(source_arg), None


def make_fallback_frame(width: int = 920, height: int = 580):
    import numpy as np

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (26, 29, 36)
    return frame


def resize_for_preview(frame, max_width: int = 960):
    import cv2

    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    return cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def compute_hud_buttons(
    frame_width: int,
    frame_height: int,
    audio: AlertAudioManager,
    flipped: bool,
) -> list[HudButton]:
    """Layout clickable buttons across two compact rows at the bottom."""
    row2_items = [
        ("1", "1:Obstacle", False),
        ("2", "2:Close", False),
        ("3", "3:Clear", False),
        ("4", "4:Stairs", False),
        ("5", "5:Door", False),
    ]
    row1_items = [
        (" ", "SPACE:Describe", False),
        ("m", "M:Muted" if audio.muted else "M:Mute", audio.muted),
        ("l", f"L:{audio.lang.upper()}", False),
        ("s", f"S:Stereo {'ON' if audio.spatial_enabled else 'OFF'}", audio.spatial_enabled),
        ("d", f"D:Dir {'ON' if audio.speak_direction else 'OFF'}", audio.speak_direction),
        ("f", f"F:Flip {'ON' if flipped else 'OFF'}", flipped),
        ("q", "Q:Quit", False),
    ]

    buttons: list[HudButton] = []
    margin = 10
    gap = 8

    for row_idx, items in enumerate((row1_items, row2_items)):
        y2 = frame_height - 8 - (1 - row_idx) * 34
        y1 = y2 - 28
        usable_w = max(200, frame_width - 2 * margin - gap * (len(items) - 1))
        btn_w = usable_w // len(items)
        x = margin
        for key, label, active in items:
            buttons.append(HudButton(key=key, label=label, rect=(x, y1, x + btn_w, y2), active=active))
            x += btn_w + gap

    return buttons


def draw_translucent_rect(frame, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], alpha: float) -> None:
    import cv2

    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(frame.shape[1], p2[0]), min(frame.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi)


def draw_overlay(
    frame,
    detections: list[Detection],
    audio: AlertAudioManager,
    sim_banner: str,
    sim_until: float,
    low_light: bool,
    fps: float,
    buttons: list[HudButton],
) -> None:
    import cv2

    h, w = frame.shape[:2]

    # Subtle 3-zone spatial guide lines (Left / Center / Right)
    top_bar_h = 98
    bottom_bar_y = h - 82
    x_left = int(w * 0.35)
    x_right = int(w * 0.65)
    cv2.line(frame, (x_left, top_bar_h), (x_left, bottom_bar_y), (75, 85, 100), 1)
    cv2.line(frame, (x_right, top_bar_h), (x_right, bottom_bar_y), (75, 85, 100), 1)
    cv2.putText(frame, "LEFT", (14, top_bar_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 155, 175), 1)
    cv2.putText(frame, "CENTER", (x_left + 12, top_bar_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 155, 175), 1)
    cv2.putText(frame, "RIGHT", (x_right + 12, top_bar_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 155, 175), 1)

    # Bounding boxes color-coded by urgency
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = (45, 70, 245) if det.urgency == "close" else (0, 220, 130)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.alert_key.upper()} [{det.zone.upper()} | {det.urgency.upper()}] {det.conf:.2f}"
        label_y = max(top_bar_h + 36, y1 - 8)
        cv2.putText(frame, tag, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    # Top translucent status HUD
    draw_translucent_rect(frame, (0, 0), (w, top_bar_h), (18, 20, 26), 0.78)
    mode_text = "MUTED" if audio.muted else "ACTIVE"
    mode_color = (60, 140, 255) if audio.muted else (0, 230, 180)
    spatial_text = "STEREO:ON" if audio.spatial_enabled else "STEREO:OFF"
    light_text = "LIGHT:LOW!" if low_light else "LIGHT:OK"
    cv2.putText(
        frame,
        f"LANG:{audio.lang.upper()}  |  MODE:{mode_text}  |  {spatial_text}  |  {light_text}  |  {fps:.0f} FPS",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        mode_color,
        2,
    )

    det_summary = ", ".join(f"{d.alert_key}({d.zone})" for d in detections[:3]) or "None"
    cv2.putText(
        frame,
        f"DETECTED: {det_summary}",
        (14, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 238, 242),
        1,
    )
    cv2.putText(
        frame,
        f"LAST ALERT: {audio.last_alert_text}  |  {audio.last_status}",
        (14, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (185, 195, 210),
        1,
    )

    # Alert banners (low-light or simulated key)
    banner_y = top_bar_h + 26
    if low_light:
        cv2.rectangle(frame, (12, banner_y), (w - 12, banner_y + 34), (25, 85, 210), -1)
        cv2.putText(
            frame,
            "LOW LIGHT / CAMERA OBSTRUCTED - DETECTION UNRELIABLE",
            (22, banner_y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        banner_y += 40

    if sim_banner and time.monotonic() < sim_until:
        cv2.rectangle(frame, (12, banner_y), (w - 12, banner_y + 34), (0, 105, 195), -1)
        cv2.putText(
            frame,
            f"[SIMULATED] {sim_banner}",
            (22, banner_y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )

    # Bottom interactive button bar
    draw_translucent_rect(frame, (0, bottom_bar_y), (w, h), (18, 20, 26), 0.82)
    for btn in buttons:
        x1, y1, x2, y2 = btn.rect
        bg = (35, 115, 175) if btn.active else (46, 52, 64)
        border = (110, 190, 255) if btn.active else (95, 105, 125)
        cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1)
        cv2.putText(
            frame,
            btn.label,
            (x1 + 8, y2 - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 244, 248),
            1,
        )


def run() -> int:
    args = parse_args()

    try:
        import cv2
    except ImportError:
        print(
            "Missing OpenCV (cv2). Install dependencies first:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    model = None
    if not args.no_detector:
        try:
            from ultralytics import YOLO
        except ImportError:
            print(
                "Missing ultralytics. Install dependencies or pass --no-detector:\n"
                "  pip install -r requirements.txt",
                file=sys.stderr,
            )
            return 1
        model_path = Path(args.model)
        if not model_path.exists() and (BASE_DIR / args.model).exists():
            model_path = BASE_DIR / args.model
        print(f"Loading YOLO model '{model_path}'...")
        model = YOLO(str(model_path))
        # Warm up PyTorch/YOLO once so the live loop and window stay responsive from frame 1
        model.predict(make_fallback_frame(args.imgsz, args.imgsz), imgsz=args.imgsz, verbose=False)

    target_objects, priorities, (close_area_ratio, close_height_ratio) = load_config(MAPPINGS_PATH)
    audio = AlertAudioManager(
        ASSETS_DIR,
        default_lang="kn",
        cooldown_seconds=args.cooldown,
        spatial_enabled=not args.no_spatial,
        speak_direction=not args.no_speak_dir,
    )
    stabilizer = DetectionStabilizer(confirm_frames=2, window_seconds=1.5)

    headless = args.headless or not display_available()
    if headless:
        print("[INFO] No usable display detected; running in headless mode.")
        if args.duration <= 0:
            print("[INFO] Press Ctrl-C to stop (or pass --duration SECONDS).")

    cap, static_image = open_video_source(args.source)
    camera_ok = (cap is not None and cap.isOpened()) or (static_image is not None)
    if not camera_ok:
        print(
            f"[WARN] Could not open video source '{args.source}'. "
            "Running in fallback canvas mode so simulated keys and Spacebar still work."
        )

    flipped = args.flip
    sim_banner = ""
    sim_until = 0.0
    dark_frames = 0
    low_light = False
    last_low_light_alert = 0.0

    clicked_keys: list[str] = []
    buttons_ref: list[HudButton] = []

    def on_mouse(event: int, mx: int, my: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for btn in buttons_ref:
            x1, y1, x2, y2 = btn.rect
            if x1 <= mx <= x2 and y1 <= my <= y2:
                clicked_keys.append(btn.key)
                break

    window_name = "Smart Goggles Prototype (Kannada / Tulu)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, on_mouse)

    audio.play_earcon("startup")
    started_at = time.monotonic()
    prev_frame_time = started_at
    fps = 0.0

    try:
        while True:
            now = time.monotonic()
            if args.duration > 0 and now - started_at >= args.duration:
                break

            dt = max(1e-4, now - prev_frame_time)
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else 1.0 / dt
            prev_frame_time = now

            if static_image is not None:
                frame = resize_for_preview(static_image.copy(), max_width=960)
                if flipped:
                    frame = cv2.flip(frame, 1)
            elif camera_ok and cap is not None:
                ok, frame = cap.read()
                if not ok:
                    if not args.source.isdigit() and Path(args.source).is_file():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print("[WARN] Frame capture failed; switching to fallback canvas.")
                    camera_ok = False
                    frame = make_fallback_frame()
                else:
                    frame = resize_for_preview(frame, max_width=960)
                    if flipped:
                        frame = cv2.flip(frame, 1)
            else:
                frame = make_fallback_frame()
                cv2.putText(
                    frame,
                    "NO CAMERA DETECTED - CLICK OR PRESS KEYS 1-5 / SPACE",
                    (130, 290),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (155, 175, 205),
                    2,
                )

            fh, fw = frame.shape[:2]

            # Low-light / obstructed camera detection (only on live camera feed)
            if camera_ok:
                mean_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
                if mean_luma < 28.0:
                    dark_frames += 1
                else:
                    dark_frames = 0
                low_light = dark_frames >= 15
                if low_light and not audio.muted and now - last_low_light_alert >= 12.0:
                    last_low_light_alert = now
                    if audio.resolve_clip("low_light") is not None:
                        audio.trigger("low_light", bypass_cooldown=True)
                    else:
                        audio.last_alert_text = "LOW LIGHT"
                        audio.last_status = "Low light / camera blocked"
                        audio.play_earcon("low_light_cue")
            else:
                low_light = False

            detections: list[Detection] = []
            if model is not None and camera_ok:
                results = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)
                for res in results:
                    names = res.names
                    for box in res.boxes:
                        cls_id = int(box.cls[0])
                        raw_label = names[cls_id]
                        alert_key = target_objects.get(raw_label)
                        if alert_key is None:
                            continue

                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        zone, pan = compute_zone_and_pan(x1, x2, fw)
                        urgency, area_ratio = compute_urgency(
                            x1,
                            y1,
                            x2,
                            y2,
                            fw,
                            fh,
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

            # Trigger highest-priority confirmed detection
            for det in ranked:
                if stabilizer.is_confirmed(det, now=now):
                    audio.trigger(
                        det.alert_key,
                        pan=det.pan,
                        zone=det.zone,
                        urgency=det.urgency,
                        include_direction=True,
                    )
                    break

            if not headless:
                buttons_ref = compute_hud_buttons(fw, fh, audio, flipped)
                draw_overlay(
                    frame,
                    ranked,
                    audio,
                    sim_banner,
                    sim_until,
                    low_light,
                    fps,
                    buttons_ref,
                )
                cv2.imshow(window_name, frame)
                key_code = cv2.waitKey(1) & 0xFF
            else:
                key_code = -1
                time.sleep(0.03)

            pending_actions: list[str] = []
            if clicked_keys:
                pending_actions.extend(clicked_keys)
                clicked_keys.clear()
            if key_code in (ord("q"), 27):
                pending_actions.append("q")
            elif key_code not in (-1, 255):
                pending_actions.append(chr(key_code).lower())

            should_quit = False
            for ch in pending_actions:
                if ch == "q":
                    should_quit = True
                    break
                if ch == " ":
                    summary_items = [
                        (d.alert_key, d.zone, d.urgency, d.pan) for d in ranked[:2]
                    ]
                    audio.describe_scene(summary_items)
                elif ch == "m":
                    audio.toggle_mute()
                elif ch == "l":
                    audio.toggle_language()
                elif ch == "s":
                    audio.toggle_spatial()
                elif ch == "d":
                    audio.toggle_speak_direction()
                elif ch == "f":
                    flipped = not flipped
                    audio.play_earcon("lang", interrupt=True)
                elif ch in KEYS:
                    alert_key, display_name = KEYS[ch]
                    sim_banner = f"{display_name} (key {ch})"
                    sim_until = time.monotonic() + 2.5
                    urg = "close" if alert_key in ("close", "stairs") else "ahead"
                    audio.trigger(
                        alert_key,
                        bypass_cooldown=True,
                        urgency=urg,
                        interrupt=True,
                        is_manual=True,
                    )

            if should_quit:
                break
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        audio.stop()
        if cap is not None:
            cap.release()
        if not headless:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(run())

"""2.5D first-person simulated world and ultrasonic sensor model for Smart Goggles demos."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_IMGS_DIR = ROOT_DIR / "Smart-glasses-for-blind" / "test_imgs"

VIEW_W = 860
VIEW_H = 560
PANEL_W = 340
TOTAL_W = VIEW_W + PANEL_W
TOTAL_H = VIEW_H

COURSE_LENGTH_M = 128.0


@dataclass
class WorldEntity:
    """An object or hazard placed in 2.5D world coordinates (x lateral, z forward)."""

    entity_id: str
    kind: str  # 'person' | 'vehicle' | 'obstacle' | 'stairs' | 'door'
    label: str
    x: float  # lateral meters (-3.5 left .. +3.5 right)
    z: float  # forward meters (0 .. 128)
    width_m: float
    height_m: float
    vx: float = 0.0
    vz: float = 0.0
    min_x: float = -3.0
    max_x: float = 3.0
    min_z: float = 0.0
    max_z: float = COURSE_LENGTH_M
    base_x: float = field(init=False)
    base_z: float = field(init=False)

    def __post_init__(self) -> None:
        self.base_x = self.x
        self.base_z = self.z

    def reset(self) -> None:
        self.x = self.base_x
        self.z = self.base_z

    def update(self, dt: float) -> None:
        if self.vx != 0.0:
            self.x += self.vx * dt
            if self.x < self.min_x or self.x > self.max_x:
                self.x = max(self.min_x, min(self.max_x, self.x))
                self.vx = -self.vx
        if self.vz != 0.0:
            self.z += self.vz * dt
            if self.z < self.min_z or self.z > self.max_z:
                self.z = self.max_z if self.vz < 0 else self.min_z


@dataclass(frozen=True)
class ScenarioZone:
    index: int
    name: str
    start_z: float
    end_z: float
    spawn_z: float
    description: str


SCENARIOS: list[ScenarioZone] = [
    ScenarioZone(
        1,
        "1. Pedestrian (Left)",
        0.0,
        24.0,
        4.0,
        "Person ahead on left -> YOLO + Left stereo pan",
    ),
    ScenarioZone(
        2,
        "2. Approaching Vehicle",
        24.0,
        52.0,
        27.0,
        "Bus/Car ahead -> High-priority CLOSE escalation",
    ),
    ScenarioZone(
        3,
        "3. Sidewalk Barrier",
        52.0,
        74.0,
        54.0,
        "Obstacle ahead -> YOLO/ToF distance warning",
    ),
    ScenarioZone(
        4,
        "4. Door & Stairs",
        74.0,
        96.0,
        75.0,
        "Door & stairs (missed by COCO) -> Sensor triggers",
    ),
    ScenarioZone(
        5,
        "5. Dark Corridor",
        96.0,
        112.0,
        97.0,
        "Low light tunnel -> Camera brightness warning",
    ),
    ScenarioZone(
        6,
        "6. Open Courtyard",
        112.0,
        130.0,
        113.0,
        "Clear path ahead -> Press SPACE to verify",
    ),
]


def build_default_entities() -> list[WorldEntity]:
    """Create the 6-scenario street-to-building demonstration course."""
    return [
        WorldEntity(
            entity_id="pedestrian_1",
            kind="person",
            label="Pedestrian",
            x=-1.15,
            z=16.0,
            width_m=0.85,
            height_m=1.75,
            vx=0.25,
            min_x=-1.6,
            max_x=-0.5,
        ),
        WorldEntity(
            entity_id="bus_1",
            kind="vehicle",
            label="City Bus",
            x=0.75,
            z=44.5,
            width_m=3.4,
            height_m=2.1,
            vz=-0.75,
            min_z=33.0,
            max_z=47.0,
        ),
        WorldEntity(
            entity_id="car_1",
            kind="vehicle",
            label="Parked Car",
            x=-1.45,
            z=38.0,
            width_m=2.1,
            height_m=1.5,
        ),
        WorldEntity(
            entity_id="barrier_1",
            kind="obstacle",
            label="Sidewalk Bollard",
            x=0.10,
            z=64.0,
            width_m=0.90,
            height_m=1.10,
        ),
        WorldEntity(
            entity_id="door_1",
            kind="door",
            label="Entrance Door",
            x=-0.35,
            z=82.5,
            width_m=1.40,
            height_m=2.25,
        ),
        WorldEntity(
            entity_id="stairs_1",
            kind="stairs",
            label="Staircase",
            x=0.45,
            z=90.5,
            width_m=2.20,
            height_m=1.60,
        ),
    ]


def _load_crop(filename: str, crop_box: tuple[float, float, float, float] | None = None) -> np.ndarray | None:
    path = TEST_IMGS_DIR / filename
    if not path.is_file():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    if crop_box is not None:
        h, w = img.shape[:2]
        x1 = max(0, int(crop_box[0] * w))
        y1 = max(0, int(crop_box[1] * h))
        x2 = min(w, int(crop_box[2] * w))
        y2 = min(h, int(crop_box[3] * h))
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]
    return img


def load_world_sprites() -> dict[str, np.ndarray]:
    """Load real-world test crops so YOLOv8 detects simulated entities reliably."""
    sprites: dict[str, np.ndarray] = {}
    # Full-frame or clean central crops from the repo's verified test images
    candidates = {
        "person": ("IMG_c8213f52-9788-4da5-b79a-4ebe7b1005fc.jpg", (0.36, 0.25, 0.64, 0.90)),
        "bus": ("blue-bus-moving-on-the-road-in-city-in-early-morning.jpg", (0.12, 0.20, 0.88, 0.88)),
        "car": ("IMG_aed8306d-b479-4378-8d5b-4b803ccd0ec0.jpg", (0.04, 0.25, 0.96, 0.78)),
        "door": ("IMG_3ce1d8ad-f303-4b4d-8df1-9a34840b91fa.jpg", (0.08, 0.20, 0.76, 0.98)),
    }
    for key, (fname, box) in candidates.items():
        img = _load_crop(fname, box)
        if img is not None:
            sprites[key] = img
    return sprites


class SimulatedWorld:
    """Maintains player state, moving obstacles, ultrasonic sensing, and 2.5D rendering."""

    def __init__(self) -> None:
        self.entities = build_default_entities()
        self.sprites = load_world_sprites()
        self.player_x = 0.0
        self.player_z = 2.0
        self.walk_speed = 3.2  # m/s
        self.strafe_speed = 2.2  # m/s
        self.auto_walk = False

    def reset(self) -> None:
        self.player_x = 0.0
        self.player_z = 2.0
        for ent in self.entities:
            ent.reset()

    def current_scenario(self) -> ScenarioZone:
        for sc in SCENARIOS:
            if sc.start_z <= self.player_z < sc.end_z:
                return sc
        return SCENARIOS[-1]

    def jump_to_scenario(self, index_1_based: int) -> ScenarioZone:
        idx = max(1, min(len(SCENARIOS), index_1_based)) - 1
        sc = SCENARIOS[idx]
        self.player_x = 0.0
        self.player_z = sc.spawn_z
        for ent in self.entities:
            ent.reset()
        return sc

    def step(self, dt: float, move_forward: float = 0.0, move_lateral: float = 0.0) -> None:
        """Advance moving obstacles and player position."""
        for ent in self.entities:
            ent.update(dt)

        if self.auto_walk and move_forward == 0.0:
            # Slow down smoothly when approaching a close hazard, loop at end
            dist, _ = self.measure_ultrasonic()
            speed_scale = 0.55 if (dist is not None and dist < 2.5) else 1.0
            self.player_z += self.walk_speed * 0.75 * speed_scale * dt
            if self.player_z >= COURSE_LENGTH_M - 1.0:
                self.reset()
        else:
            self.player_z = max(0.0, min(COURSE_LENGTH_M, self.player_z + move_forward * self.walk_speed * dt))

        self.player_x = max(-2.4, min(2.4, self.player_x + move_lateral * self.strafe_speed * dt))

    def ambient_brightness_factor(self) -> float:
        """Return lighting multiplier [0.10 .. 1.0] (dims smoothly in Scenario 5)."""
        if 96.0 <= self.player_z <= 112.0:
            # Fade down into darkness in the tunnel, fade back out near 112m
            center = 104.0
            dist_from_center = abs(self.player_z - center)
            if dist_from_center <= 5.0:
                return 0.12
            return min(1.0, 0.12 + (dist_from_center - 5.0) / 3.0 * 0.88)
        return 1.0

    def measure_ultrasonic(self, max_range_m: float = 7.5) -> tuple[float | None, WorldEntity | None]:
        """Simulate forward ultrasonic/ToF sensor reading within a +/- 1.25m cone."""
        nearest_dist: float | None = None
        nearest_ent: WorldEntity | None = None
        for ent in self.entities:
            dz = ent.z - self.player_z
            if not (0.3 <= dz <= max_range_m):
                continue
            half_corridor = 0.65 + ent.width_m * 0.45
            if abs(ent.x - self.player_x) <= half_corridor:
                dist = math.hypot(ent.x - self.player_x, dz)
                if nearest_dist is None or dist < nearest_dist:
                    nearest_dist = dist
                    nearest_ent = ent
        return nearest_dist, nearest_ent

    def render_camera_frame(self) -> np.ndarray:
        """Render the 2.5D first-person Smart Goggles camera view (VIEW_W x VIEW_H)."""
        frame = np.zeros((VIEW_H, VIEW_W, 3), dtype=np.uint8)
        horizon_y = int(VIEW_H * 0.42)

        # Sky / indoor ceiling gradient
        is_indoor = 74.0 <= self.player_z <= 112.0
        sky_top = (42, 46, 56) if is_indoor else (185, 145, 95)
        sky_bot = (75, 80, 92) if is_indoor else (225, 205, 175)
        for y in range(horizon_y):
            t = y / max(1, horizon_y - 1)
            col = tuple(int(sky_top[c] * (1 - t) + sky_bot[c] * t) for c in range(3))
            frame[y, :] = col

        # Ground plane (sidewalk/asphalt or indoor floor)
        ground_far = (65, 70, 78) if is_indoor else (85, 90, 98)
        ground_near = (95, 100, 108) if is_indoor else (115, 120, 128)
        for y in range(horizon_y, VIEW_H):
            t = (y - horizon_y) / max(1, VIEW_H - horizon_y - 1)
            col = tuple(int(ground_far[c] * (1 - t) + ground_near[c] * t) for c in range(3))
            frame[y, :] = col

        # Perspective road/walkway boundaries & scrolling distance markers
        focal = 460.0
        cam_h = 1.55  # eye height in meters
        half_road_m = 2.8

        def project(wx: float, wz: float) -> tuple[int, int] | None:
            dz = wz - self.player_z
            if dz <= 0.4:
                return None
            sx = int(VIEW_W * 0.5 + (wx - self.player_x) * focal / dz)
            sy = int(horizon_y + cam_h * focal / dz)
            return sx, sy

        # Sidewalk / corridor edge lines
        for edge_x in (-half_road_m, half_road_m):
            p_near = project(edge_x, self.player_z + 0.6)
            p_far = project(edge_x, self.player_z + 40.0)
            if p_near and p_far:
                cv2.line(frame, p_near, p_far, (180, 185, 195), 2)

        # Scrolling dashed centerline & zebra stripes every 2m
        first_mark = math.ceil(self.player_z / 2.0) * 2.0
        z_mark = max(self.player_z + 0.8, first_mark)
        while z_mark < self.player_z + 36.0:
            p1 = project(-0.08, z_mark)
            p2 = project(0.08, z_mark + 0.8)
            if p1 and p2:
                cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (210, 210, 175), 2)
            # Subtle curb ticks
            if int(z_mark) % 4 == 0:
                l1 = project(-half_road_m, z_mark)
                l2 = project(-half_road_m + 0.35, z_mark)
                r1 = project(half_road_m, z_mark)
                r2 = project(half_road_m - 0.35, z_mark)
                if l1 and l2:
                    cv2.line(frame, l1, l2, (145, 150, 160), 2)
                if r1 and r2:
                    cv2.line(frame, r1, r2, (145, 150, 160), 2)
            z_mark += 2.0

        # Draw entities back-to-front (painter's algorithm)
        visible = [
            ent
            for ent in self.entities
            if 0.8 <= (ent.z - self.player_z) <= 34.0
        ]
        visible.sort(key=lambda e: e.z, reverse=True)

        for ent in visible:
            self._draw_entity(frame, ent, horizon_y, focal, cam_h)

        # Apply tunnel / low-light darkening smoothly
        bright = self.ambient_brightness_factor()
        if bright < 0.99:
            frame = np.clip(frame.astype(np.float32) * bright, 0, 255).astype(np.uint8)

        return frame

    def _draw_entity(
        self,
        frame: np.ndarray,
        ent: WorldEntity,
        horizon_y: int,
        focal: float,
        cam_h: float,
    ) -> None:
        dz = ent.z - self.player_z
        cx = int(VIEW_W * 0.5 + (ent.x - self.player_x) * focal / dz)
        bottom_y = int(horizon_y + cam_h * focal / dz)
        pix_h = max(16, int(ent.height_m * focal / dz))
        pix_w = max(14, int(ent.width_m * focal / dz))

        x1 = cx - pix_w // 2
        y1 = bottom_y - pix_h
        x2 = x1 + pix_w
        y2 = bottom_y

        # Ground contact shadow
        sh_y1 = max(0, bottom_y - max(3, pix_h // 16))
        sh_y2 = min(VIEW_H, bottom_y + max(3, pix_h // 18))
        sh_x1 = max(0, x1 + pix_w // 10)
        sh_x2 = min(VIEW_W, x2 - pix_w // 10)
        if sh_x2 > sh_x1 and sh_y2 > sh_y1:
            cv2.ellipse(
                frame,
                ((sh_x1 + sh_x2) // 2, (sh_y1 + sh_y2) // 2),
                (max(4, (sh_x2 - sh_x1) // 2), max(2, (sh_y2 - sh_y1) // 2)),
                0,
                0,
                360,
                (35, 38, 44),
                -1,
            )

        sprite_key = None
        if ent.kind == "person":
            sprite_key = "person"
        elif ent.kind == "vehicle":
            sprite_key = "bus" if "bus" in ent.entity_id else "car"
        elif ent.kind == "door":
            sprite_key = "door"

        sprite = self.sprites.get(sprite_key) if sprite_key else None
        if sprite is not None:
            self._blit_sprite(frame, sprite, x1, y1, x2, y2)
        elif ent.kind == "stairs":
            self._draw_stairs(frame, x1, y1, x2, y2)
        else:
            self._draw_barrier(frame, x1, y1, x2, y2)

    @staticmethod
    def _blit_sprite(
        frame: np.ndarray,
        sprite: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> None:
        tw = max(1, x2 - x1)
        th = max(1, y2 - y1)
        resized = cv2.resize(sprite, (tw, th), interpolation=cv2.INTER_AREA)

        fx1 = max(0, x1)
        fy1 = max(0, y1)
        fx2 = min(frame.shape[1], x2)
        fy2 = min(frame.shape[0], y2)
        if fx2 <= fx1 or fy2 <= fy1:
            return

        sx1 = fx1 - x1
        sy1 = fy1 - y1
        sx2 = sx1 + (fx2 - fx1)
        sy2 = sy1 + (fy2 - fy1)
        frame[fy1:fy2, fx1:fx2] = resized[sy1:sy2, sx1:sx2]

    @staticmethod
    def _draw_stairs(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
        steps = 7
        total_h = max(14, y2 - y1)
        step_h = total_h / steps
        for i in range(steps):
            sy1 = int(y1 + i * step_h)
            sy2 = int(y1 + (i + 1) * step_h)
            inset = int((steps - 1 - i) * (x2 - x1) * 0.04)
            rx1 = max(0, x1 + inset)
            rx2 = min(frame.shape[1], x2 - inset)
            ry1 = max(0, sy1)
            ry2 = min(frame.shape[0], sy2)
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            shade = 110 + i * 16
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (shade, shade, shade + 8), -1)
            cv2.line(frame, (rx1, ry1), (rx2, ry1), (225, 200, 60), 2)
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (45, 45, 50), 1)

    @staticmethod
    def _draw_barrier(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
        rx1 = max(0, x1)
        ry1 = max(0, y1)
        rx2 = min(frame.shape[1], x2)
        ry2 = min(frame.shape[0], y2)
        if rx2 <= rx1 or ry2 <= ry1:
            return
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (40, 130, 235), -1)
        stripe_h = max(6, (ry2 - ry1) // 5)
        cv2.rectangle(frame, (rx1, ry1 + stripe_h), (rx2, min(ry2, ry1 + 2 * stripe_h)), (235, 235, 240), -1)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (20, 24, 30), 2)

    def render_radar_minimap(self, width: int = 300, height: int = 190) -> np.ndarray:
        """Render top-down mini-map showing the user, FOV cone, and nearby hazards."""
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:] = (22, 26, 34)

        px_center = width // 2
        py_user = height - 26
        scale_x = 34.0  # pixels per meter laterally
        scale_z = 9.0   # pixels per meter forward (shows ~17m ahead)

        # Range arcs (2m, 5m, 10m)
        for ring_m in (2.0, 5.0, 10.0):
            r = int(ring_m * scale_z)
            cv2.ellipse(panel, (px_center, py_user), (r, r), 0, 200, 340, (52, 60, 74), 1)
            cv2.putText(
                panel,
                f"{int(ring_m)}m",
                (px_center + r - 18, py_user - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (110, 120, 140),
                1,
            )

        # Camera FOV cone
        cone_len = int(15.0 * scale_z)
        cone_dx = int(cone_len * 0.52)
        cv2.line(panel, (px_center, py_user), (px_center - cone_dx, py_user - cone_len), (70, 110, 150), 1)
        cv2.line(panel, (px_center, py_user), (px_center + cone_dx, py_user - cone_len), (70, 110, 150), 1)

        # Nearby entities
        for ent in self.entities:
            dz = ent.z - self.player_z
            if -1.5 <= dz <= 17.5:
                mx = int(px_center + (ent.x - self.player_x) * scale_x)
                my = int(py_user - dz * scale_z)
                if 10 <= mx <= width - 10 and 12 <= my <= height - 10:
                    col = {
                        "vehicle": (50, 80, 255),
                        "stairs": (0, 195, 255),
                        "door": (235, 165, 50),
                        "person": (60, 230, 140),
                        "obstacle": (45, 145, 245),
                    }.get(ent.kind, (200, 200, 200))
                    cv2.circle(panel, (mx, my), 6, col, -1)
                    cv2.putText(
                        panel,
                        ent.kind[:3].upper(),
                        (mx + 8, my + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        col,
                        1,
                    )

        # Wearer triangle
        pts = np.array(
            [[px_center, py_user - 8], [px_center - 7, py_user + 6], [px_center + 7, py_user + 6]],
            dtype=np.int32,
        )
        cv2.fillPoly(panel, [pts], (0, 235, 200))
        cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (65, 75, 95), 1)
        return panel

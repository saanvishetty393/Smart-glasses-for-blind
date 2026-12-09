"""Tests for the 2.5D simulated world, ultrasonic sensing, and live YOLO detection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parent
ROOT_DIR = SIM_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from main import load_target_objects
from simulated_world.world_engine import SCENARIOS, VIEW_H, VIEW_W, SimulatedWorld


class TestSimulatedWorld(unittest.TestCase):
    def test_all_six_scenarios_render_and_radar_works(self) -> None:
        world = SimulatedWorld()
        for sc in SCENARIOS:
            world.jump_to_scenario(sc.index)
            frame = world.render_camera_frame()
            self.assertEqual(frame.shape, (VIEW_H, VIEW_W, 3))
            self.assertEqual(frame.dtype, np.uint8)
            radar = world.render_radar_minimap()
            self.assertEqual(radar.shape[2], 3)

    def test_ultrasonic_sensor_detects_door_stairs_and_obstacle(self) -> None:
        world = SimulatedWorld()
        world.jump_to_scenario(3)  # Barrier at z=64.0
        world.player_z = 61.5
        dist, ent = world.measure_ultrasonic()
        self.assertIsNotNone(dist)
        self.assertIsNotNone(ent)
        self.assertEqual(ent.kind, "obstacle")

        world.jump_to_scenario(4)  # Door at z=82.5, Stairs at z=90.5
        world.player_z = 80.0
        dist_door, ent_door = world.measure_ultrasonic()
        self.assertIsNotNone(dist_door)
        self.assertEqual(ent_door.kind, "door")

        world.player_z = 88.0
        dist_stairs, ent_stairs = world.measure_ultrasonic()
        self.assertIsNotNone(dist_stairs)
        self.assertEqual(ent_stairs.kind, "stairs")

    def test_dark_corridor_triggers_low_light_luma(self) -> None:
        world = SimulatedWorld()
        world.jump_to_scenario(5)
        world.player_z = 104.0
        frame = world.render_camera_frame()
        mean_luma = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
        self.assertLess(mean_luma, 28.0)

    def test_yolo_detects_person_and_vehicle_in_rendered_world(self) -> None:
        from ultralytics import YOLO

        model = YOLO(str(ROOT_DIR / "yolov8n.pt"))
        targets = load_target_objects(ROOT_DIR / "mappings.json")
        world = SimulatedWorld()

        # Scenario 1: approach pedestrian
        world.jump_to_scenario(1)
        world.player_z = 10.5
        person_frame = world.render_camera_frame()
        res_p = model.predict(person_frame, conf=0.45, imgsz=416, verbose=False)[0]
        alerts_p = {
            targets.get(res_p.names[int(b.cls[0])])
            for b in res_p.boxes
            if targets.get(res_p.names[int(b.cls[0])])
        }
        self.assertIn("person", alerts_p)

        # Scenario 2: approach city bus / car
        world.jump_to_scenario(2)
        world.player_z = 36.0
        veh_frame = world.render_camera_frame()
        res_v = model.predict(veh_frame, conf=0.45, imgsz=416, verbose=False)[0]
        alerts_v = {
            targets.get(res_v.names[int(b.cls[0])])
            for b in res_v.boxes
            if targets.get(res_v.names[int(b.cls[0])])
        }
        self.assertIn("vehicle", alerts_v)


if __name__ == "__main__":
    unittest.main()

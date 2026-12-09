"""Unit tests for clip lookup, cooldowns, stereo panning, zones, urgency, and priority."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from audio import AlertAudioManager
from main import (
    KEYS,
    Detection,
    DetectionStabilizer,
    compute_urgency,
    compute_zone_and_pan,
    load_config,
    load_target_objects,
    rank_detections,
)

PROJECT_DIR = Path(__file__).resolve().parent


class TestCoreLogic(unittest.TestCase):
    def test_mappings_and_keys_cover_expected_alerts(self) -> None:
        targets = load_target_objects(PROJECT_DIR / "mappings.json")
        _, priorities, (close_area, close_height) = load_config(PROJECT_DIR / "mappings.json")
        self.assertIn("person", targets)
        self.assertEqual(targets["person"], "person")
        self.assertEqual(targets["chair"], "obstacle")
        self.assertGreater(priorities["vehicle"], priorities["obstacle"])
        self.assertGreater(close_area, 0.0)
        self.assertGreater(close_height, 0.0)
        self.assertEqual(KEYS["4"][0], "stairs")
        self.assertEqual(KEYS["5"][0], "door")

    def test_project_assets_resolve_all_configured_alerts(self) -> None:
        targets = load_target_objects(PROJECT_DIR / "mappings.json")
        mgr = AlertAudioManager(PROJECT_DIR / "assets", default_lang="kn")
        for alert_key in set(targets.values()):
            self.assertIsNotNone(mgr.resolve_clip(alert_key), f"Missing clip for {alert_key}")
        for alert_key, _ in KEYS.values():
            self.assertIsNotNone(mgr.resolve_clip(alert_key), f"Missing clip for key {alert_key}")
        for direction in ("left", "right"):
            self.assertIsNotNone(mgr.resolve_clip(direction))
        self.assertIsNotNone(mgr.resolve_clip("obstacle_ahead"))
        self.assertIsNotNone(mgr.resolve_clip("obstacle_close"))

    def test_clip_resolution_supports_both_naming_conventions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            kn = assets / "kn"
            kn.mkdir(parents=True)
            (kn / "person.mp3").write_bytes(b"fake")
            (kn / "stairs_kn.mp3").write_bytes(b"fake")

            mgr = AlertAudioManager(assets, default_lang="kn", cooldown_seconds=5.0)
            self.assertEqual(mgr.resolve_clip("person"), kn / "person.mp3")
            self.assertEqual(mgr.resolve_clip("stairs"), kn / "stairs_kn.mp3")
            self.assertIsNone(mgr.resolve_clip("missing"))

    def test_cooldown_and_close_escalation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            kn = assets / "kn"
            kn.mkdir(parents=True)
            (kn / "person.mp3").write_bytes(b"fake")

            mgr = AlertAudioManager(
                assets, default_lang="kn", cooldown_seconds=5.0, urgent_cooldown_seconds=2.5
            )
            mgr._player_cmd = None

            with patch("audio.time.monotonic", side_effect=[100.0, 102.0, 102.5, 103.5, 106.0]):
                # Ahead triggers at t=100.0
                self.assertTrue(mgr.trigger("person", urgency="ahead"))
                # Same 'ahead' blocked within 5s (t=102.0)
                self.assertFalse(mgr.trigger("person", urgency="ahead"))
                # Escalating 'ahead' -> 'close' fires immediately at t=102.5
                self.assertTrue(mgr.trigger("person", urgency="close"))
                # Repeat 'close' blocked within 2.5s (t=103.5)
                self.assertFalse(mgr.trigger("person", urgency="close"))
                # Repeat 'close' allowed after 2.5s (t=106.0)
                self.assertTrue(mgr.trigger("person", urgency="close"))

    def test_mute_blocks_auto_alerts_but_allows_manual(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            kn = assets / "kn"
            kn.mkdir(parents=True)
            (kn / "person.mp3").write_bytes(b"fake")
            (kn / "stairs.mp3").write_bytes(b"fake")

            mgr = AlertAudioManager(assets, default_lang="kn")
            mgr._player_cmd = None

            self.assertTrue(mgr.toggle_mute())
            self.assertFalse(mgr.trigger("person", is_manual=False))
            self.assertTrue(mgr.trigger("stairs", bypass_cooldown=True, is_manual=True))
            self.assertFalse(mgr.toggle_mute())

    def test_language_toggle_stays_kn_without_tulu_clips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            kn = assets / "kn"
            kn.mkdir(parents=True)
            (kn / "person.mp3").write_bytes(b"fake")
            (assets / "tulu").mkdir()

            mgr = AlertAudioManager(assets, default_lang="kn")
            self.assertEqual(mgr.toggle_language(), "kn")

            (assets / "tulu" / "person.mp3").write_bytes(b"fake")
            self.assertEqual(mgr.toggle_language(), "tulu")
            self.assertEqual(mgr.toggle_language(), "kn")

    def test_stereo_pan_command_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = AlertAudioManager(Path(tmp), default_lang="kn", spatial_enabled=True)
            mgr._player_cmd = ["mpv", "--no-video", "--really-quiet"]
            clip = Path(tmp) / "person.mp3"

            left_cmd = mgr._build_play_cmd(clip, pan=-0.9)
            self.assertTrue(any("pan=stereo" in part for part in left_cmd))
            center_cmd = mgr._build_play_cmd(clip, pan=0.0)
            self.assertFalse(any("pan=stereo" in part for part in center_cmd))

    def test_zones_urgency_priority_and_stabilizer(self) -> None:
        zone_l, pan_l = compute_zone_and_pan(10, 110, 1000)
        zone_c, _ = compute_zone_and_pan(450, 550, 1000)
        zone_r, pan_r = compute_zone_and_pan(800, 950, 1000)
        self.assertEqual(zone_l, "left")
        self.assertLess(pan_l, 0.0)
        self.assertEqual(zone_c, "center")
        self.assertEqual(zone_r, "right")
        self.assertGreater(pan_r, 0.0)

        urg_far, _ = compute_urgency(0, 0, 100, 100, 1000, 1000)
        urg_close, _ = compute_urgency(0, 0, 600, 500, 1000, 1000)
        self.assertEqual(urg_far, "ahead")
        self.assertEqual(urg_close, "close")

        bottle = Detection("obstacle", "chair", 0.9, (0, 0, 200, 200), "center", 0.0, "ahead", 0.04, 45)
        vehicle = Detection("vehicle", "car", 0.85, (0, 0, 150, 150), "left", -0.7, "ahead", 0.02, 100)
        ranked = rank_detections([bottle, vehicle], {"obstacle": 45, "vehicle": 100})
        self.assertEqual(ranked[0].alert_key, "vehicle")

        stab = DetectionStabilizer(confirm_frames=2, window_seconds=0.7)
        self.assertFalse(stab.is_confirmed(bottle, now=10.0))
        self.assertTrue(stab.is_confirmed(bottle, now=10.2))

    def test_speak_direction_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = AlertAudioManager(Path(tmp), default_lang="kn", speak_direction=True)
            self.assertFalse(mgr.toggle_speak_direction())
            self.assertTrue(mgr.toggle_speak_direction())


if __name__ == "__main__":
    unittest.main()

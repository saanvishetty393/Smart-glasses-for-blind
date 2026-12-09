"""Non-blocking audio playback, stereo panning, earcons, and cooldown manager."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from pathlib import Path


class AlertAudioManager:
    """Resolves alert keys to language-specific MP3 clips and enforces cooldowns."""

    CLIP_ALIASES: dict[str, tuple[str, ...]] = {
        "obstacle": ("obstacle", "obstacle_ahead"),
        "obstacle_ahead": ("obstacle_ahead", "obstacle"),
        "close": ("close", "obstacle_close"),
        "obstacle_close": ("obstacle_close", "close"),
    }

    def __init__(
        self,
        assets_dir: Path,
        default_lang: str = "kn",
        cooldown_seconds: float = 5.0,
        urgent_cooldown_seconds: float = 2.5,
        spatial_enabled: bool = True,
        speak_direction: bool = True,
    ) -> None:
        self.assets_dir = Path(assets_dir)
        self.sfx_dir = self.assets_dir / "sfx"
        self.lang = default_lang
        self.cooldown_seconds = cooldown_seconds
        self.urgent_cooldown_seconds = min(cooldown_seconds, urgent_cooldown_seconds)
        self.spatial_enabled = spatial_enabled
        self.speak_direction = speak_direction
        self.muted = False

        self.last_triggered: dict[str, float] = {}
        self.last_urgency: dict[str, str] = {}
        self.last_alert_text: str = "None"
        self.last_status: str = "Ready"

        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._process: subprocess.Popen[bytes] | None = None
        self._worker: threading.Thread | None = None
        self._player_cmd = self._detect_player()

    @staticmethod
    def _detect_player() -> list[str] | None:
        """Pick an installed CLI audio player for non-blocking MP3 playback."""
        if shutil.which("mpv"):
            return ["mpv", "--no-video", "--really-quiet"]
        if shutil.which("ffplay"):
            return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
        if shutil.which("mpg123"):
            return ["mpg123", "-q"]
        return None

    @property
    def supports_stereo(self) -> bool:
        return self._player_cmd is not None and self._player_cmd[0] == "mpv"

    def available_languages(self) -> list[str]:
        """Return language subdirectories that contain at least one MP3 file."""
        langs: list[str] = []
        if not self.assets_dir.exists():
            return langs
        for entry in sorted(self.assets_dir.iterdir()):
            if entry.is_dir() and entry.name != "sfx" and any(entry.glob("*.mp3")):
                langs.append(entry.name)
        return langs

    def toggle_language(self) -> str:
        """Toggle between Kannada and Tulu if Tulu clips are present."""
        available = self.available_languages()
        if "tulu" not in available:
            self.lang = "kn"
            self.last_status = "Tulu clips not found (KN only)"
            self.play_earcon("lang", interrupt=True)
            return self.lang
        self.lang = "tulu" if self.lang == "kn" else "kn"
        self.last_status = f"Language -> {self.lang.upper()}"
        self.play_earcon("lang", interrupt=True)
        return self.lang

    def toggle_mute(self) -> bool:
        """Toggle continuous auto-alert muting (earcon still confirms toggle)."""
        self.muted = not self.muted
        if self.muted:
            self.last_status = "Muted (Space/1-5 still active)"
            self.play_earcon("mute", interrupt=True)
        else:
            self.last_status = "Alerts Active"
            self.play_earcon("unmute", interrupt=True)
        return self.muted

    def toggle_spatial(self) -> bool:
        """Toggle left/right stereo panning for headphone guidance."""
        self.spatial_enabled = not self.spatial_enabled
        state = "ON" if self.spatial_enabled else "OFF"
        self.last_status = f"Stereo Panning -> {state}"
        self.play_earcon("lang", interrupt=True)
        return self.spatial_enabled

    def toggle_speak_direction(self) -> bool:
        """Toggle spoken left/right clips after object alerts."""
        self.speak_direction = not self.speak_direction
        state = "ON" if self.speak_direction else "OFF"
        self.last_status = f"Spoken Direction -> {state}"
        self.play_earcon("lang", interrupt=True)
        return self.speak_direction

    def resolve_clip(self, alert_key: str) -> Path | None:
        """Find `<alert>.mp3` or `<alert>_<lang>.mp3` (with aliases) under `assets/<lang>/`."""
        lang_dir = self.assets_dir / self.lang
        names = self.CLIP_ALIASES.get(alert_key, (alert_key,))
        for name in names:
            for path in (
                lang_dir / f"{name}.mp3",
                lang_dir / f"{name}_{self.lang}.mp3",
            ):
                if path.is_file():
                    return path
        return None

    def resolve_sfx(self, name: str) -> Path | None:
        path = self.sfx_dir / f"{name}.mp3"
        return path if path.is_file() else None

    def is_playing(self) -> bool:
        """Return True while an audio clip or sequence is still playing."""
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return True
            if self._process is not None and self._process.poll() is None:
                return True
            self._process = None
            self._worker = None
            return False

    def cooldown_remaining(
        self,
        alert_key: str,
        now: float | None = None,
        urgency: str = "ahead",
    ) -> float:
        """Seconds remaining before `alert_key` can fire again."""
        if now is None:
            now = time.monotonic()
        last = self.last_triggered.get(alert_key)
        if last is None:
            return 0.0
        # Escalate immediately if an obstacle moved from 'ahead' to 'close'
        if urgency == "close" and self.last_urgency.get(alert_key) != "close":
            return 0.0
        window = (
            self.urgent_cooldown_seconds
            if urgency == "close"
            else self.cooldown_seconds
        )
        return max(0.0, window - (now - last))

    def _build_play_cmd(self, clip: Path, pan: float) -> list[str]:
        assert self._player_cmd is not None
        cmd = list(self._player_cmd)
        if self.supports_stereo and self.spatial_enabled and abs(pan) > 0.05:
            # Keep >= 0.18 in the opposite ear so alerts stay audible on single-earbud setups
            clamped = max(-1.0, min(1.0, pan))
            left_gain = max(0.18, min(1.0, 1.0 - max(0.0, clamped)))
            right_gain = max(0.18, min(1.0, 1.0 - max(0.0, -clamped)))
            cmd.append(
                f"--af=lavfi=[aformat=channel_layouts=stereo,"
                f"pan=stereo|c0={left_gain:.2f}*c0|c1={right_gain:.2f}*c1]"
            )
        cmd.append(str(clip))
        return cmd

    def _stop_locked(self) -> None:
        self._cancel_event.set()
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def _start_sequence(self, clips: list[tuple[Path, float]], interrupt: bool) -> None:
        if self._player_cmd is None or not clips:
            return

        with self._lock:
            if interrupt:
                self._stop_locked()
            self._cancel_event = threading.Event()
            cancel_event = self._cancel_event

            def _runner() -> None:
                for clip_path, pan in clips:
                    if cancel_event.is_set():
                        break
                    cmd = self._build_play_cmd(clip_path, pan)
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    with self._lock:
                        self._process = proc
                    while proc.poll() is None:
                        if cancel_event.is_set():
                            proc.terminate()
                            try:
                                proc.wait(timeout=0.5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                                proc.wait(timeout=0.5)
                            break
                        time.sleep(0.02)
                    else:
                        proc.wait()
                with self._lock:
                    self._process = None

            worker = threading.Thread(target=_runner, daemon=True)
            self._worker = worker
            worker.start()

    def play_earcon(self, name: str, pan: float = 0.0, interrupt: bool = False) -> bool:
        """Play a short non-verbal UI/hazard sound cue from assets/sfx/."""
        if not interrupt and self.is_playing():
            return False
        sfx = self.resolve_sfx(name)
        if sfx is None or self._player_cmd is None:
            return False
        self._start_sequence([(sfx, pan)], interrupt=interrupt)
        return True

    def trigger(
        self,
        alert_key: str,
        bypass_cooldown: bool = False,
        pan: float = 0.0,
        zone: str = "center",
        urgency: str = "ahead",
        include_direction: bool = False,
        interrupt: bool = False,
        is_manual: bool = False,
    ) -> bool:
        """Play an alert (plus optional urgent earcon / direction) if allowed."""
        if self.muted and not is_manual:
            return False

        now = time.monotonic()

        if not bypass_cooldown and self.cooldown_remaining(alert_key, now, urgency=urgency) > 0.0:
            return False

        if not interrupt and self.is_playing():
            return False

        clip = self.resolve_clip(alert_key)
        if clip is None:
            self.last_triggered[alert_key] = now
            self.last_urgency[alert_key] = urgency
            self.last_alert_text = f"{alert_key} (missing {self.lang} mp3)"
            self.last_status = f"Missing clip: {self.lang}/{alert_key}.mp3"
            print(f"[WARN] Missing audio clip for '{alert_key}' in '{self.lang}'")
            return False

        sequence: list[tuple[Path, float]] = []
        if urgency == "close":
            urgent_sfx = self.resolve_sfx("urgent")
            if urgent_sfx is not None:
                sequence.append((urgent_sfx, pan))

        sequence.append((clip, pan))

        if include_direction and self.speak_direction and zone in ("left", "right"):
            dir_clip = self.resolve_clip(zone)
            if dir_clip is not None:
                sequence.append((dir_clip, pan))

        zone_tag = f" {zone.upper()}" if zone != "center" else ""
        urg_tag = " CLOSE!" if urgency == "close" else ""

        self.last_triggered[alert_key] = now
        self.last_urgency[alert_key] = urgency
        self.last_alert_text = f"{alert_key}{urg_tag}{zone_tag} ({self.lang.upper()})"

        if self._player_cmd is None:
            self.last_status = "Install mpv or ffmpeg for audio"
            print(f"[ALERT:{self.lang.upper()}] {alert_key}{urg_tag}{zone_tag} -> {clip.name}")
            return True

        self._start_sequence(sequence, interrupt=interrupt)
        pan_note = f" [pan {pan:+.1f}]" if self.spatial_enabled and abs(pan) > 0.05 else ""
        self.last_status = f"Playing {clip.name}{pan_note}"
        print(f"[ALERT:{self.lang.upper()}] {alert_key}{urg_tag}{zone_tag} -> {clip.name}")
        return True

    def describe_scene(self, detections: list[tuple[str, str, str, float]]) -> bool:
        """Speak top 1-2 detected items on-demand (Spacebar), or 'clear' if empty."""
        if not detections:
            clear_sfx = self.resolve_sfx("clear_chime")
            clear_clip = self.resolve_clip("clear")
            seq: list[tuple[Path, float]] = []
            if clear_sfx is not None:
                seq.append((clear_sfx, 0.0))
            if clear_clip is not None:
                seq.append((clear_clip, 0.0))
            self.last_alert_text = f"clear ({self.lang.upper()})"
            self.last_status = "Scene Check: Path Clear"
            if self._player_cmd is not None and seq:
                self._start_sequence(seq, interrupt=True)
            print(f"[DESCRIBE:{self.lang.upper()}] Path clear")
            return True

        seq = []
        summary_parts: list[str] = []
        for alert_key, zone, urgency, pan in detections[:2]:
            clip = self.resolve_clip(alert_key)
            if clip is None:
                continue
            if urgency == "close":
                urgent_sfx = self.resolve_sfx("urgent")
                if urgent_sfx is not None and not seq:
                    seq.append((urgent_sfx, pan))
            seq.append((clip, pan))
            if zone in ("left", "right"):
                dir_clip = self.resolve_clip(zone)
                if dir_clip is not None:
                    seq.append((dir_clip, pan))
            elif urgency == "close":
                close_clip = self.resolve_clip("close")
                if close_clip is not None and alert_key != "close":
                    seq.append((close_clip, pan))
            summary_parts.append(f"{alert_key}({zone})")

        summary = ", ".join(summary_parts) if summary_parts else "none"
        self.last_alert_text = f"Describe: {summary}"
        self.last_status = f"Scene Check: {summary}"
        if self._player_cmd is not None and seq:
            self._start_sequence(seq, interrupt=True)
        print(f"[DESCRIBE:{self.lang.upper()}] {summary}")
        return bool(seq or self._player_cmd is None)

    def stop(self) -> None:
        """Terminate any active audio playback process on exit."""
        with self._lock:
            self._stop_locked()
            self._worker = None

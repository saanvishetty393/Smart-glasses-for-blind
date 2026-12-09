"""Generate placeholder Kannada MP3 clips and UI earcons for offline testing."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
KN_DIR = ASSETS_DIR / "kn"
TULU_DIR = ASSETS_DIR / "tulu"
SFX_DIR = ASSETS_DIR / "sfx"

# Distinct frequencies (Hz) for offline tone placeholders + Kannada text for gTTS
CLIPS: dict[str, tuple[int, str]] = {
    "person": (523, "ಮುಂದೆ ವ್ಯಕ್ತಿ ಇದ್ದಾರೆ"),
    "vehicle": (440, "ಮುಂದೆ ವಾಹನ ಬರುತ್ತಿದೆ"),
    "obstacle": (349, "ಮುಂದೆ ಅಡೆತಡೆ ಇದೆ"),
    "close": (880, "ಅಡೆತಡೆ ತುಂಬಾ ಹತ್ತಿರದಲ್ಲಿದೆ, ನಿಲ್ಲಿ"),
    "clear": (784, "ದಾರಿ ಸ್ಪಷ್ಟವಾಗಿದೆ"),
    "stairs": (392, "ಮುಂದೆ ಮೆಟ್ಟಿಲುಗಳಿವೆ, ಎಚ್ಚರಿಕೆ"),
    "door": (494, "ಮುಂದೆ ಬಾಗಿಲು ಇದೆ"),
    "left": (466, "ಎಡಭಾಗದಲ್ಲಿ"),
    "right": (622, "ಬಲಭಾಗದಲ್ಲಿ"),
}

# Short UI/hazard earcon filter expressions for ffmpeg
EARCONS: dict[str, str] = {
    "startup": "sine=f=523:d=0.09[a];sine=f=659:d=0.12[b];[a][b]concat=n=2:v=0:a=1,volume=0.35",
    "urgent": "sine=f=988:d=0.07[a];anullsrc=d=0.04[s];sine=f=988:d=0.08[b];[a][s][b]concat=n=3:v=0:a=1,volume=0.45",
    "mute": "sine=f=523:d=0.07[a];sine=f=392:d=0.10[b];[a][b]concat=n=2:v=0:a=1,volume=0.35",
    "unmute": "sine=f=392:d=0.07[a];sine=f=523:d=0.10[b];[a][b]concat=n=2:v=0:a=1,volume=0.35",
    "lang": "sine=f=660:d=0.08,volume=0.30",
    "clear_chime": "sine=f=587:d=0.07[a];sine=f=784:d=0.10[b];[a][b]concat=n=2:v=0:a=1,volume=0.30",
    "low_light_cue": "sine=f=311:d=0.14,volume=0.35",
}


def generate_with_gtts(out_path: Path, text: str) -> bool:
    try:
        from gtts import gTTS
    except ImportError:
        return False
    tts = gTTS(text=text, lang="kn")
    tts.save(str(out_path))
    return True


def generate_tone_with_ffmpeg(out_path: Path, freq_hz: int) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:duration=0.35",
            "-acodec",
            "libmp3lame",
            "-q:a",
            "6",
            str(out_path),
        ],
        check=True,
    )


def generate_earcon_with_ffmpeg(out_path: Path, filter_graph: str) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-filter_complex",
            filter_graph,
            "-acodec",
            "libmp3lame",
            "-q:a",
            "6",
            str(out_path),
        ],
        check=True,
    )


def main() -> int:
    KN_DIR.mkdir(parents=True, exist_ok=True)
    TULU_DIR.mkdir(parents=True, exist_ok=True)
    SFX_DIR.mkdir(parents=True, exist_ok=True)
    (TULU_DIR / ".gitkeep").touch()

    has_ffmpeg = shutil.which("ffmpeg") is not None
    used_gtts = False

    for name, (freq, kn_text) in CLIPS.items():
        out_path = KN_DIR / f"{name}.mp3"
        if not out_path.exists():
            if generate_with_gtts(out_path, kn_text):
                used_gtts = True
                print(f"[gTTS]   Created {out_path.relative_to(ASSETS_DIR.parent)}")
            elif has_ffmpeg:
                generate_tone_with_ffmpeg(out_path, freq)
                print(f"[ffmpeg] Created placeholder tone {out_path.relative_to(ASSETS_DIR.parent)}")
            else:
                print(f"[ERROR] Neither gTTS nor ffmpeg available to create {out_path}")
                return 1

    if has_ffmpeg:
        for name, graph in EARCONS.items():
            out_path = SFX_DIR / f"{name}.mp3"
            if not out_path.exists():
                generate_earcon_with_ffmpeg(out_path, graph)
                print(f"[sfx]    Created earcon {out_path.relative_to(ASSETS_DIR.parent)}")

    mode = "Kannada gTTS clips" if used_gtts else "offline tone placeholders (swap with Person B's recordings later)"
    print(f"Done. Assets ready in {ASSETS_DIR} ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

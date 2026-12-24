"""Audio I/O helpers built around ffmpeg."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .dependencies import require_dependency

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg", ".webm", ".mkv", ".mov"}


def validate_audio_file(audio_path: Path) -> None:
    """Validate audio file existence and extension."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Input file not found: {audio_path}")
    if not audio_path.is_file():
        raise ValueError(f"Input path is not a file: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported audio format '{audio_path.suffix}'. Supported extensions: {allowed}"
        )


def load_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000):
    """Decode audio to mono float32 waveform in the range [-1.0, 1.0]."""
    np = require_dependency("numpy")
    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(audio_path.resolve()),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install FFmpeg and add its bin directory to PATH") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode '{audio_path}': {stderr}") from exc

    audio = np.frombuffer(result.stdout, np.int16).astype(np.float32)
    audio /= 32768.0
    return audio

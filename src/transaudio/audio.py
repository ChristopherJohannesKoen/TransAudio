"""Audio I/O helpers built around ffmpeg."""

from __future__ import annotations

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
    ffmpeg = require_dependency("ffmpeg", "ffmpeg-python")
    np = require_dependency("numpy")

    try:
        out, _ = (
            ffmpeg.input(str(audio_path), threads=0)
            .output(
                "pipe:",
                format="s16le",
                acodec="pcm_s16le",
                ac=1,
                ar=str(sample_rate),
            )
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as exc:
        stderr = (
            exc.stderr.decode("utf-8", errors="ignore") if exc.stderr else "Unknown ffmpeg error"
        )
        raise RuntimeError(f"ffmpeg failed to decode '{audio_path}': {stderr}") from exc

    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0

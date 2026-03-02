# ruff: noqa: E402, I001

"""Legacy diagnostic wrapper for ffmpeg availability."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from transaudio.diagnostics import ffmpeg_available


if __name__ == "__main__":
    if ffmpeg_available():
        print("ffmpeg is available.")
    else:
        print("ffmpeg is not available. Check installation and PATH.")

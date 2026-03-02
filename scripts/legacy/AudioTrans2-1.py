# ruff: noqa: E402, I001

"""Legacy wrapper for AudioTrans2-1.py behavior."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from transaudio.legacy import run_legacy_profile


if __name__ == "__main__":
    raise SystemExit(run_legacy_profile("legacy-2-1"))

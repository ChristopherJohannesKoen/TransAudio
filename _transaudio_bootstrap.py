"""Allow root-level scripts to import the src-layout package without installation."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_src_on_path() -> None:
    root = Path(__file__).resolve().parent
    src = root / "src"
    src_path = str(src)
    if src.is_dir() and src_path not in sys.path:
        sys.path.insert(0, src_path)

"""Small diagnostics used by compatibility scripts."""

from __future__ import annotations

import subprocess

from .dependencies import require_dependency


def ffmpeg_available() -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return False
    except subprocess.CalledProcessError:
        return False
    return True


def cuda_available() -> bool:
    torch = require_dependency("torch")
    return bool(torch.cuda.is_available())

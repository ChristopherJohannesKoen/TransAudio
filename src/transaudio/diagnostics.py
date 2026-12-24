"""Local diagnostics. No model downloads or credentials required."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .dependencies import require_dependency
from .models import MANIFEST, model_dir, status


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def cuda_available() -> bool:
    """Compatibility diagnostic for the original PyTorch script."""
    return bool(require_dependency("torch").cuda.is_available())


@lru_cache
def prepare_cuda() -> object:
    """Find the environment's cuBLAS before CTranslate2 tries to load it."""
    dirs = [Path(p) / "nvidia" / "cublas" for p in sys.path if p]
    if sys.platform == "win32":
        for root in dirs:
            folder = root / "bin"
            if (folder / "cublas64_12.dll").is_file():
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
                return os.add_dll_directory(str(folder))
    elif sys.platform == "linux":
        for root in dirs:
            so = root / "lib" / "libcublas.so.12"
            if so.is_file():
                return ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
    return None


def check_cuda() -> None:
    ct = require_dependency("ctranslate2")
    if not ct.get_cuda_device_count():
        raise RuntimeError("No CUDA device visible to CTranslate2")
    prepare_cuda()
    ctypes.CDLL("cublas64_12.dll" if sys.platform == "win32" else "libcublas.so.12")
    if "int8_float16" not in ct.get_supported_compute_types("cuda"):
        raise RuntimeError("GPU lacks int8_float16 support")


def list_models() -> None:
    for name, spec in MANIFEST.items():
        print(f"{name:12} {status(name):8} {spec['repo']}  {model_dir(name)}")


def doctor() -> int:
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    print("FFmpeg", shutil.which("ffmpeg") or "missing")
    missing = not ffmpeg_available()
    for package in (
        "faster-whisper",
        "ctranslate2",
        "ffmpeg-python",
        "huggingface-hub",
        "nvidia-cublas-cu12",
        "openai-whisper",
        "torch",
        "pyannote.audio",
    ):
        optional = package in {"nvidia-cublas-cu12", "openai-whisper", "torch", "pyannote.audio"}
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = "not installed" if optional else "missing"
            missing |= not optional
        print(package, installed, "(optional)" if optional else "")
    try:
        check_cuda()
        print("CUDA 12 cuBLAS and int8_float16 available")
    except (RuntimeError, ImportError, OSError, ValueError) as exc:
        print(f"CUDA unavailable ({exc}). Automatic mode will use CPU.")
    list_models()
    return int(missing)

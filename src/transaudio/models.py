"""Pinned Hub snapshots. Small files use Git blob IDs, large files use SHA-256."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from .dependencies import require_dependency

MANIFEST = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))


def model_dir(name: str) -> Path:
    root = Path(os.environ.get("TRANSAUDIO_CACHE", Path.home() / ".cache" / "transaudio"))
    return root.expanduser() / name / MANIFEST[name]["revision"]


def valid_file(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    if len(expected) == 40:
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    else:
        digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def status(name: str) -> str:
    directory = model_dir(name)
    files = MANIFEST[name]["files"]
    if not all((directory / f).is_file() for f in files):
        return "missing"
    return "ready" if all(valid_file(directory / f, h) for f, h in files.items()) else "corrupt"


def resolve_model(name: str, *, offline: bool, token: str | None = None) -> Path:
    spec = MANIFEST[name]
    directory = model_dir(name)
    for filename, expected in spec["files"].items():
        path = directory / filename
        if valid_file(path, expected):
            continue
        if offline:
            raise RuntimeError(f"Offline: {name}/{filename} missing or corrupt in {directory}")
        hub = require_dependency("huggingface_hub", "huggingface-hub")
        print(f"Downloading {name}/{filename}", file=sys.stderr)
        try:
            hub.hf_hub_download(
                repo_id=spec["repo"],
                filename=filename,
                revision=spec["revision"],
                local_dir=directory,
                token=token if name == "community-1" else False,
                force_download=path.exists(),
            )
        except Exception as exc:
            message = f"Download failed for {name}/{filename} ({type(exc).__name__})."
            if name == "community-1":
                message += (
                    f" Accept access at https://huggingface.co/{spec['repo']}"
                    " and set HUGGINGFACE_TOKEN or use hf auth login."
                )
            raise RuntimeError(message) from None
        if not valid_file(path, expected):
            raise RuntimeError(f"Checksum mismatch: {path}. Retry online to repair it.")
    return directory

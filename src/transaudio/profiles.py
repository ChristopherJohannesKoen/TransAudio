"""Predefined configuration profiles for transcription modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TranscriptionMode = Literal["full", "chunked", "diarized"]


@dataclass(frozen=True)
class ProfilePreset:
    """Named defaults for CLI users and legacy script compatibility."""

    key: str
    description: str
    mode: TranscriptionMode
    model: str
    chunk_seconds: int = 30
    diarization_model: str = "pyannote/speaker-diarization"


PROFILE_DEFAULT = "modern"

PROFILE_PRESETS: dict[str, ProfilePreset] = {
    "modern": ProfilePreset(
        key="modern",
        description="Balanced defaults for general transcription workloads.",
        mode="chunked",
        model="small",
        chunk_seconds=30,
    ),
    "legacy-1": ProfilePreset(
        key="legacy-1",
        description="Equivalent behavior to AudioTrans.py (single-pass, small model).",
        mode="full",
        model="small",
    ),
    "legacy-2-0": ProfilePreset(
        key="legacy-2-0",
        description="Equivalent baseline to AudioTrans2-0.py (chunked, large model).",
        mode="chunked",
        model="large",
        chunk_seconds=30,
    ),
    "legacy-2-1": ProfilePreset(
        key="legacy-2-1",
        description="Equivalent baseline to AudioTrans2-1.py (chunked, large model).",
        mode="chunked",
        model="large",
        chunk_seconds=30,
    ),
    "legacy-3-0": ProfilePreset(
        key="legacy-3-0",
        description="Equivalent baseline to AudioTrans3-0.py (diarized, small model).",
        mode="diarized",
        model="small",
    ),
    "legacy-3-1": ProfilePreset(
        key="legacy-3-1",
        description="Equivalent baseline to AudioTrans3-1.py (diarized, small model).",
        mode="diarized",
        model="small",
    ),
    "legacy-3-2": ProfilePreset(
        key="legacy-3-2",
        description="Equivalent baseline to AusioTrans3-2.py (diarized, medium model).",
        mode="diarized",
        model="medium",
    ),
}


def list_profiles() -> list[ProfilePreset]:
    """Return available profiles sorted by name."""
    return sorted(PROFILE_PRESETS.values(), key=lambda preset: preset.key)


def resolve_profile(profile_name: str) -> ProfilePreset:
    """Look up a profile by key and raise a clear error when unknown."""
    try:
        return PROFILE_PRESETS[profile_name]
    except KeyError as exc:
        known_profiles = ", ".join(sorted(PROFILE_PRESETS))
        raise KeyError(f"Unknown profile '{profile_name}'. Available: {known_profiles}") from exc

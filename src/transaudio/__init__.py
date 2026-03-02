"""TransAudio: speech-to-text utilities with optional speaker diarization."""

from .pipeline import RunConfig, transcribe_file
from .profiles import PROFILE_DEFAULT, PROFILE_PRESETS, list_profiles, resolve_profile

__all__ = [
    "RunConfig",
    "transcribe_file",
    "PROFILE_DEFAULT",
    "PROFILE_PRESETS",
    "list_profiles",
    "resolve_profile",
]

"""TransAudio: speech-to-text utilities with optional speaker diarization."""

from .pipeline import Session, transcribe_file
from .profiles import PROFILE_DEFAULT, PROFILE_PRESETS, list_profiles, resolve_profile
from .schema import RunConfig, Segment, Transcript, Word

__all__ = [
    "Session",
    "RunConfig",
    "Transcript",
    "Word",
    "Segment",
    "transcribe_file",
    "PROFILE_DEFAULT",
    "PROFILE_PRESETS",
    "list_profiles",
    "resolve_profile",
]

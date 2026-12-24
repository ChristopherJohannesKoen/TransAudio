"""Public configuration and JSON-compatible transcription results."""

from __future__ import annotations

from dataclasses import dataclass, field

COMMUNITY = "pyannote/speaker-diarization-community-1"


@dataclass
class RunConfig:
    """Existing Python callers retain their Whisper defaults. The CLI selects a profile."""

    mode: str = "chunked"
    model: str = "small"
    sample_rate: int = 16000
    chunk_seconds: int = 30
    language: str | None = None
    device: str | None = None
    fp16: bool | None = None
    diarization_model: str = COMMUNITY
    hf_token: str | None = field(default=None, repr=False)
    show_progress: bool = True
    engine: str = "whisper"
    offline: bool = False
    vad: bool = True
    beam_size: int = 1
    condition_on_previous_text: bool = False
    min_speakers: int | None = None
    max_speakers: int | None = None

    def validate(self) -> None:
        if self.mode not in {"full", "chunked", "diarized"}:
            raise ValueError(f"Unsupported mode: {self.mode}")
        if self.engine not in {"whisper", "faster-whisper"}:
            raise ValueError(f"Unsupported engine: {self.engine}")
        if self.device not in {None, "cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda")
        if self.sample_rate != 16000:
            raise ValueError("Whisper requires 16000 Hz. FFmpeg resamples the input automatically.")
        if not 1 <= self.chunk_seconds <= 30 or self.beam_size < 1:
            raise ValueError("Use chunks of 1 to 30 seconds and a positive beam size")
        if self.engine == "faster-whisper":
            if self.model not in {"fluister", "swivuriso", "turbo"}:
                raise ValueError(f"Unknown faster-whisper model: {self.model}")
            if self.model == "swivuriso" and self.language:
                raise ValueError(
                    "The african profile requires automatic detection. Omit --language."
                )
            if self.model == "fluister" and self.language not in {"en", "af"}:
                raise ValueError("Fluister requires en or af")
        if self.min_speakers is not None or self.max_speakers is not None:
            if self.mode != "diarized":
                raise ValueError("Speaker counts require --mode diarized")
            low = self.min_speakers if self.min_speakers is not None else 1
            high = self.max_speakers if self.max_speakers is not None else low
            if low < 1 or high < low:
                raise ValueError("Speaker counts must be positive with minimum <= maximum")


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None


@dataclass
class Transcript:
    segments: list[Segment]
    language: str | None
    model: str
    device: str
    duration_seconds: float
    engine: str
    processing_seconds: float = 0

    @property
    def text(self) -> str:
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

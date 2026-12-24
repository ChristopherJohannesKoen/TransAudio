"""Offline speaker turns and alignment on the original audio timeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .dependencies import require_dependency
from .models import resolve_model
from .schema import COMMUNITY, RunConfig, Segment, Word

Turn = tuple[float, float, str]


def assign_speakers(segments: list[Segment], turns: list[Turn]) -> list[Segment]:
    """Assign every word once, choosing the earliest turn on equal overlap."""
    ordered = sorted(turns)
    result: list[Segment] = []
    cursor = 0
    for segment in segments:
        # Keep untimed text even when the aligner couldn't return word boundaries.
        for word in segment.words or [Word(segment.start, segment.end, segment.text)]:
            while cursor < len(ordered) and ordered[cursor][1] <= word.start:
                cursor += 1
            speaker = "UNKNOWN"
            best = 0.0
            for index in range(cursor, len(ordered)):
                start, end, name = ordered[index]
                if start >= word.end:
                    break
                overlap = min(word.end, end) - max(word.start, start)
                if overlap > best:
                    speaker, best = name, overlap
            word.speaker = speaker
            if result and result[-1].speaker == speaker and word.start - result[-1].end <= 1.5:
                previous = result[-1]
                previous.words.append(word)
                previous.end = max(previous.end, word.end)
                if not segment.words or word is segment.words[0]:
                    previous.text += " " + word.text.strip()
                else:
                    previous.text += word.text
            else:
                result.append(Segment(word.start, word.end, word.text.strip(), [word], speaker))
    return result


class SpeakerPipeline:
    """Community-1 runs locally, including when the Hub is unavailable."""

    def __init__(self, config: RunConfig):
        self.config = config
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if config.diarization_model in {COMMUNITY, "pyannote/speaker-diarization"}:
            directory = resolve_model("community-1", offline=config.offline, token=config.hf_token)
        else:
            directory = Path(config.diarization_model).expanduser()
            if not directory.is_dir():
                raise ValueError("Provide a local diarization model folder or Community-1")
        self.torch = require_dependency("torch")
        module = require_dependency("pyannote.audio", "pyannote.audio")
        self.pipeline = module.Pipeline.from_pretrained(str(directory.resolve()))
        if self.pipeline is None:
            raise RuntimeError("Could not load local diarization pipeline")

    def identify(self, audio: Any, device: str) -> list[Turn]:
        # Pass the same resampled waveform to both models to avoid frame drift.
        params = {}
        if self.config.min_speakers is not None:
            params["min_speakers"] = self.config.min_speakers
        if self.config.max_speakers is not None:
            params["max_speakers"] = self.config.max_speakers
        waveform = self.torch.from_numpy(audio).unsqueeze(0)
        try:
            self.pipeline.to(self.torch.device(device))
            output = self.pipeline({"waveform": waveform, "sample_rate": 16000}, **params)
            annotation = output.exclusive_speaker_diarization
            return [
                (float(t.start), float(t.end), str(label))
                for t, _, label in annotation.itertracks(yield_label=True)
            ]
        finally:
            if device == "cuda":
                self.pipeline.to(self.torch.device("cpu"))
                self.torch.cuda.empty_cache()

"""Shared file and batch transcription session."""

from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

from .audio import load_audio_ffmpeg, validate_audio_file
from .engines import Recognizer
from .output import write_outputs
from .schema import RunConfig as RunConfig
from .schema import Transcript
from .speakers import SpeakerPipeline, assign_speakers


class Session:
    """Reuse loaded models across sequential recordings, never across profiles."""

    def __init__(self, config: RunConfig):
        config.validate()
        self.config = config
        self.recognizer: Recognizer | None = None
        self.speakers: SpeakerPipeline | None = None

    def transcribe(self, audio_file: str | Path) -> Transcript:
        started = perf_counter()
        path = Path(audio_file).expanduser()
        validate_audio_file(path)
        cfg = self.config
        audio = load_audio_ffmpeg(path, sample_rate=cfg.sample_rate)
        if not len(audio):
            raise ValueError("No audio samples were decoded")
        if cfg.mode == "diarized" and self.speakers is None:
            self.speakers = SpeakerPipeline(cfg)
        if self.recognizer is None:
            self.recognizer = Recognizer(cfg)
        engine = self.recognizer
        segments, language = engine.decode(audio)
        if self.speakers is not None and segments:
            turns = self._turns(engine, self.speakers, audio)
            segments = assign_speakers(segments, turns)
        return Transcript(
            segments,
            language,
            cfg.model,
            engine.device,
            len(audio) / cfg.sample_rate,
            cfg.engine,
            round(perf_counter() - started, 3),
        )

    def _turns(self, engine, speakers, audio):
        # The GPU is shared. Never keep both large models resident on it.
        if engine.device != "cuda" or not speakers.torch.cuda.is_available():
            return speakers.identify(audio, "cpu")
        if engine.fast:
            engine.model.model.unload_model(to_cpu=True)
        else:
            engine.model.to("cpu")
            speakers.torch.cuda.empty_cache()
        try:
            try:
                return speakers.identify(audio, "cuda")
            except RuntimeError as exc:
                if self.config.device or "out of memory" not in str(exc).lower():
                    raise
                print(
                    "Warning: speaker model exceeded GPU memory. Retrying on CPU.", file=sys.stderr
                )
            return speakers.identify(audio, "cpu")
        finally:
            if engine.fast:
                engine.model.model.load_model()
            else:
                engine.model.to("cuda")


def transcribe_file(audio_file: str | Path, output_file: str | Path, config: RunConfig) -> Path:
    """Compatibility API for writing a single plain-text transcript."""
    output = Path(output_file).expanduser()
    transcript = Session(config).transcribe(audio_file)
    write_outputs(transcript, {"txt": output}, Path(audio_file).expanduser(), overwrite=True)
    return output

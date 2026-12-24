"""Speech recognizers. Each instance owns one reusable model."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .dependencies import require_dependency
from .diagnostics import check_cuda
from .models import resolve_model, valid_file
from .schema import RunConfig, Segment, Word


def load_fast(config: RunConfig, device: str, path: Path) -> Any:
    if device == "cuda":
        check_cuda()
    fw = require_dependency("faster_whisper", "faster-whisper")
    compute = "int8_float16" if device == "cuda" and config.fp16 is not False else "int8"
    return fw.WhisperModel(str(path), device=device, compute_type=compute, local_files_only=True)


def load_legacy(config: RunConfig, device: str) -> Any:
    whisper = require_dependency("whisper", "openai-whisper")
    name = config.model
    if config.offline and name in whisper._MODELS:
        url = whisper._MODELS[name]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper"
        path = cache / url.split("/")[-1]
        if not valid_file(path, url.split("/")[-2]):
            raise RuntimeError(f"Offline: missing or corrupt Whisper checkpoint {path}")
        name = str(path)
    if config.offline and not Path(name).is_file():
        raise RuntimeError(f"Offline: unknown Whisper checkpoint {name}")
    return whisper.load_model(name, device=device)


def speech_windows(audio: Any, cfg: RunConfig) -> list[tuple[int, int]]:
    """Keep short utterances intact. Split long speech at pauses, never over 30s."""
    limit = cfg.sample_rate * (cfg.chunk_seconds if cfg.mode == "chunked" else 30)
    if not cfg.vad:
        return [(i, min(i + limit, len(audio))) for i in range(0, len(audio), limit)]
    vad = require_dependency("faster_whisper.vad", "faster-whisper")
    ranges = vad.get_speech_timestamps(
        audio, max_speech_duration_s=limit / cfg.sample_rate, min_silence_duration_ms=600
    )
    if ranges and len(audio) <= limit:
        return [(0, len(audio))]
    windows: list[tuple[int, int]] = []
    for interval in ranges:
        start, end = interval["start"], interval["end"]
        if windows and end - windows[-1][0] <= limit and start - windows[-1][1] < cfg.sample_rate:
            windows[-1] = (windows[-1][0], end)
        else:
            windows.extend((i, min(i + limit, end)) for i in range(start, end, limit))
    return windows


def _segment(item: Any, offset: float = 0) -> Segment:
    words = [Word(float(w.start) + offset, float(w.end) + offset, w.word) for w in item.words or []]
    return Segment(float(item.start) + offset, float(item.end) + offset, item.text.strip(), words)


def _split_pauses(segment: Segment) -> list[Segment]:
    """Restored VAD timestamps can put distant words in a single ASR segment."""
    words = segment.words
    cuts = [i for i in range(1, len(words)) if words[i].start - words[i - 1].end > 1.5]
    if not cuts:
        return [segment]
    parts = []
    start = 0
    for cut in [*cuts, len(words)]:
        group = words[start:cut]
        text = "".join(w.text for w in group).strip()
        parts.append(Segment(group[0].start, group[-1].end, text, group))
        start = cut
    return parts


def fast_segments(model: Any, audio: Any, config: RunConfig) -> tuple[list[Segment], str | None]:
    if config.model == "turbo":
        stream, info = model.transcribe(
            audio,
            language=config.language,
            beam_size=config.beam_size,
            temperature=0.0,
            word_timestamps=True,
            vad_filter=config.vad,
            condition_on_previous_text=config.condition_on_previous_text,
            log_progress=config.show_progress,
            hallucination_silence_threshold=2.0,
            chunk_length=config.chunk_seconds if config.mode == "chunked" else 30,
        )
        return [
            part for item in stream if item.text.strip() for part in _split_pauses(_segment(item))
        ], info.language

    # Each specialist decodes one entire VAD window without timestamp tokens.
    # Advancing the iterator again seeks back to the last aligned word and can
    # repeatedly decode the trailing silence. Alignment still supplies word times.
    windows: Any = speech_windows(audio, config)
    if config.show_progress:
        windows = require_dependency("tqdm").tqdm(windows, desc="Transcribing")
    segments: list[Segment] = []
    prompt = None
    for start, end in windows:
        stream, _ = model.transcribe(
            audio[start:end],
            language=config.language,
            beam_size=config.beam_size,
            temperature=0.0,
            word_timestamps=True,
            without_timestamps=True,
            initial_prompt=prompt,
            condition_on_previous_text=False,
            vad_filter=False,
            log_progress=False,
        )
        item = next(stream, None)
        if item and item.text.strip():
            segment = _segment(item, start / config.sample_rate)
            segments.append(segment)
            if config.condition_on_previous_text:
                prompt = segment.text[-200:]
    # Stock language codes cannot represent the seven Swivuriso languages.
    return segments, config.language


def legacy_segments(
    model: Any, audio: Any, config: RunConfig, device: str
) -> tuple[list[Segment], str | None]:
    fp16 = config.fp16 if config.fp16 is not None else device == "cuda"
    if config.mode == "chunked":
        whisper = require_dependency("whisper", "openai-whisper")
        size = config.sample_rate * config.chunk_seconds
        opts = whisper.DecodingOptions(fp16=fp16, language=config.language)
        chunks: Any = range(0, len(audio), size)
        if config.show_progress:
            chunks = require_dependency("tqdm").tqdm(chunks, desc="Transcribing")
        result = []
        for start in chunks:
            window = whisper.pad_or_trim(audio[start : start + size])
            mel = whisper.log_mel_spectrogram(window, n_mels=model.dims.n_mels).to(device)
            text = whisper.decode(model, mel, opts).text.strip()
            if text:
                result.append(
                    Segment(
                        start / config.sample_rate,
                        min(start + size, len(audio)) / config.sample_rate,
                        text,
                    )
                )
        return result, config.language
    decoded = model.transcribe(
        audio,
        language=config.language,
        fp16=fp16,
        word_timestamps=True,
        verbose=False if config.show_progress else None,
    )
    result = [
        Segment(
            s["start"],
            s["end"],
            s["text"].strip(),
            [Word(w["start"], w["end"], w["word"]) for w in s.get("words", [])],
        )
        for s in decoded["segments"]
        if s["text"].strip()
    ]
    return result, decoded.get("language", config.language)


class Recognizer:
    def __init__(self, config: RunConfig):
        self.config = config
        self.fast = config.engine == "faster-whisper"
        self.device = config.device or "cuda"
        self.model: Any = None
        self.path = resolve_model(config.model, offline=config.offline) if self.fast else None

    def _decode(self, audio: Any) -> tuple[list[Segment], str | None]:
        if self.path is not None:
            if self.model is None:
                self.model = load_fast(self.config, self.device, self.path)
            return fast_segments(self.model, audio, self.config)
        if self.model is None:
            if self.device == "cuda" and not require_dependency("torch").cuda.is_available():
                raise RuntimeError("CUDA is unavailable in PyTorch")
            self.model = load_legacy(self.config, self.device)
        return legacy_segments(self.model, audio, self.config, self.device)

    def decode(self, audio: Any) -> tuple[list[Segment], str | None]:
        try:
            return self._decode(audio)
        except (RuntimeError, OSError, ValueError) as exc:
            reason = str(exc)
            gpu_failure = any(
                label in reason.lower()
                for label in (
                    "cuda",
                    "cublas",
                    "cudnn",
                    "gpu",
                    "out of memory",
                    "int8_float16",
                    "nvidia",
                )
            )
            if not gpu_failure or self.device != "cuda":
                raise
            if self.config.device:
                raise RuntimeError(f"Requested CUDA device failed: {reason}") from exc
            print(f"Warning: {reason}. Retrying on CPU.", file=sys.stderr)
        # Release the failed generator and CUDA model before retrying the entire file.
        self.model = None
        self.device = "cpu"
        return self._decode(audio)

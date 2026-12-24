"""Transcription pipeline implementations."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .audio import load_audio_ffmpeg, validate_audio_file
from .dependencies import require_dependency


@dataclass
class RunConfig:
    """Runtime configuration for transcription."""

    mode: str = "chunked"
    model: str = "small"
    sample_rate: int = 16000
    chunk_seconds: int = 30
    language: str | None = None
    device: str | None = None
    fp16: bool | None = None
    diarization_model: str = "pyannote/speaker-diarization"
    hf_token: str | None = None
    show_progress: bool = True


def _select_device(explicit_device: str | None) -> str:
    if explicit_device:
        return explicit_device

    torch = require_dependency("torch")
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_fp16(explicit_fp16: bool | None, device: str) -> bool:
    if explicit_fp16 is not None:
        return explicit_fp16
    return device == "cuda"


def _progress(iterable: Iterable[int], enabled: bool, description: str):
    if not enabled:
        return iterable

    try:
        tqdm_module = require_dependency("tqdm")
        return tqdm_module.tqdm(iterable, desc=description)
    except Exception:
        return iterable


def _load_whisper_model(model_name: str, device: str):
    whisper = require_dependency("whisper", "openai-whisper")
    return whisper.load_model(model_name).to(device)


def _run_full_transcription(audio_file: Path, config: RunConfig, device: str) -> str:
    model = _load_whisper_model(config.model, device)
    result = model.transcribe(
        str(audio_file),
        language=config.language,
        fp16=_resolve_fp16(config.fp16, device),
    )
    return str(result.get("text", "")).strip()


def _run_chunked_transcription(audio_file: Path, config: RunConfig, device: str) -> str:
    whisper = require_dependency("whisper", "openai-whisper")
    np = require_dependency("numpy")

    model = _load_whisper_model(config.model, device)
    audio = load_audio_ffmpeg(audio_file, sample_rate=config.sample_rate)

    chunk_samples = config.chunk_seconds * config.sample_rate
    if chunk_samples <= 0:
        raise ValueError("chunk_seconds must be a positive integer")

    total_chunks = max(1, math.ceil(len(audio) / chunk_samples))
    decode_options = whisper.DecodingOptions(
        fp16=_resolve_fp16(config.fp16, device),
        language=config.language,
    )

    segments: list[str] = []
    for index in _progress(range(total_chunks), config.show_progress, "Transcribing"):
        start = index * chunk_samples
        end = min((index + 1) * chunk_samples, len(audio))
        chunk = audio[start:end]
        chunk = whisper.pad_or_trim(np.array(chunk), length=chunk_samples)
        mel = whisper.log_mel_spectrogram(chunk, n_mels=model.dims.n_mels).to(device)
        result = whisper.decode(model, mel, decode_options)
        text = result.text.strip()
        if text:
            segments.append(text)

    return " ".join(segments).strip()


def _format_seconds(seconds: float) -> str:
    minutes, sec = divmod(max(0, int(seconds)), 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02}:{minute:02}:{sec:02}"


def _run_diarized_transcription(audio_file: Path, config: RunConfig, device: str) -> str:
    if not config.hf_token:
        raise ValueError(
            "Diarization requires a Hugging Face token. Set --hf-token or HUGGINGFACE_TOKEN."
        )

    whisper = require_dependency("whisper", "openai-whisper")
    np = require_dependency("numpy")
    torch = require_dependency("torch")
    pyannote_audio = require_dependency("pyannote.audio", "pyannote.audio")

    model = _load_whisper_model(config.model, device)
    pipeline = pyannote_audio.Pipeline.from_pretrained(
        config.diarization_model,
        use_auth_token=config.hf_token,
    )
    pipeline.to(torch.device(device))
    diarization = pipeline(str(audio_file))

    audio = load_audio_ffmpeg(audio_file, sample_rate=config.sample_rate)
    decode_options = whisper.DecodingOptions(
        fp16=_resolve_fp16(config.fp16, device),
        language=config.language,
    )

    lines: list[str] = []
    segments = list(diarization.itertracks(yield_label=True))
    for segment in _progress(
        range(len(segments)),
        config.show_progress,
        "Transcribing with speakers",
    ):
        turn, _, speaker = segments[segment]
        start = max(0, int(turn.start * config.sample_rate))
        end = min(len(audio), int(turn.end * config.sample_rate))
        if end <= start:
            continue

        chunk = whisper.pad_or_trim(np.array(audio[start:end]))
        mel = whisper.log_mel_spectrogram(chunk, n_mels=model.dims.n_mels).to(device)
        result = whisper.decode(model, mel, decode_options)
        text = result.text.strip()
        if not text:
            continue

        start_label = _format_seconds(turn.start)
        end_label = _format_seconds(turn.end)
        lines.append(f"[{start_label} -> {end_label}] {speaker}: {text}")

    return "\n".join(lines).strip()


def transcribe_file(audio_file: str | Path, output_file: str | Path, config: RunConfig) -> Path:
    """Transcribe `audio_file` based on `config` and write plaintext output."""
    input_path = Path(audio_file).expanduser()
    output_path = Path(output_file).expanduser()

    validate_audio_file(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = _select_device(config.device)

    if config.mode == "full":
        transcription = _run_full_transcription(input_path, config, device)
    elif config.mode == "chunked":
        transcription = _run_chunked_transcription(input_path, config, device)
    elif config.mode == "diarized":
        transcription = _run_diarized_transcription(input_path, config, device)
    else:
        raise ValueError(f"Unsupported mode: {config.mode}")

    output_path.write_text(f"{transcription}\n", encoding="utf-8")
    return output_path

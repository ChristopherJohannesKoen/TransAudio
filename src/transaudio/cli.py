"""Command-line interface for TransAudio."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .pipeline import RunConfig, transcribe_file
from .profiles import PROFILE_DEFAULT, PROFILE_PRESETS, list_profiles, resolve_profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transaudio",
        description="Audio transcription toolkit with optional speaker diarization.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe an audio/video file to plaintext.",
    )
    transcribe_parser.add_argument("input_file", type=Path, help="Path to input media file.")
    transcribe_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output text file path. Defaults to <input_stem>.txt",
    )
    transcribe_parser.add_argument(
        "--profile",
        default=PROFILE_DEFAULT,
        choices=sorted(PROFILE_PRESETS),
        help="Preset config profile.",
    )
    transcribe_parser.add_argument(
        "--mode",
        choices=["full", "chunked", "diarized"],
        help="Override profile mode.",
    )
    transcribe_parser.add_argument(
        "--model",
        help="Whisper model name (tiny, base, small, medium, large).",
    )
    transcribe_parser.add_argument(
        "--chunk-seconds",
        type=int,
        help="Chunk length in seconds (chunked mode).",
    )
    transcribe_parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Audio sample rate for preprocessing (default: 16000).",
    )
    transcribe_parser.add_argument(
        "--language",
        help="Optional language code hint for Whisper (example: en).",
    )
    transcribe_parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        help="Force compute device; defaults to auto-detect.",
    )
    transcribe_parser.add_argument(
        "--fp16",
        dest="fp16",
        action="store_true",
        help="Force FP16 decoding.",
    )
    transcribe_parser.add_argument(
        "--no-fp16",
        dest="fp16",
        action="store_false",
        help="Disable FP16 decoding.",
    )
    transcribe_parser.set_defaults(fp16=None)
    transcribe_parser.add_argument("--hf-token", help="Hugging Face token for diarization.")
    transcribe_parser.add_argument(
        "--hf-token-env",
        default="HUGGINGFACE_TOKEN",
        help="Environment variable name used for HF token fallback.",
    )
    transcribe_parser.add_argument(
        "--diarization-model",
        help="Hugging Face diarization model id.",
    )
    transcribe_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars.",
    )

    subparsers.add_parser("profiles", help="List available transcription profiles.")
    return parser


def _default_output_path(input_file: Path, output_file: Path | None) -> Path:
    if output_file is not None:
        return output_file
    return input_file.with_suffix(".txt")


def _build_config(args: argparse.Namespace) -> RunConfig:
    preset = resolve_profile(args.profile)
    mode = args.mode or preset.mode
    model = args.model or preset.model
    chunk_seconds = args.chunk_seconds if args.chunk_seconds is not None else preset.chunk_seconds
    diarization_model = args.diarization_model or preset.diarization_model
    hf_token = args.hf_token or os.getenv(args.hf_token_env)

    return RunConfig(
        mode=mode,
        model=model,
        sample_rate=args.sample_rate,
        chunk_seconds=chunk_seconds,
        language=args.language,
        device=args.device,
        fp16=args.fp16,
        diarization_model=diarization_model,
        hf_token=hf_token,
        show_progress=not args.no_progress,
    )


def _run_transcribe(args: argparse.Namespace) -> int:
    output_file = _default_output_path(args.input_file, args.output)
    config = _build_config(args)
    result_path = transcribe_file(args.input_file, output_file, config)
    print(f"Transcription saved to: {result_path}")
    return 0


def _run_profiles() -> int:
    print("Available profiles:")
    for profile in list_profiles():
        print(
            f"- {profile.key}: mode={profile.mode}, model={profile.model} | {profile.description}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "transcribe":
            return _run_transcribe(args)
        if args.command == "profiles":
            return _run_profiles()
        parser.error(f"Unsupported command: {args.command}")
    except Exception as exc:  # pragma: no cover - handled for CLI user experience
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for local transcription."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from .batch import run_batch
from .diagnostics import doctor, list_models
from .models import MANIFEST, resolve_model
from .output import FORMATS, check_outputs, write_outputs
from .pipeline import RunConfig, Session
from .profiles import PROFILE_DEFAULT, PROFILE_PRESETS, list_profiles, resolve_profile


def _formats(value: str) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(item.strip().lower() for item in value.split(",")))
    if not set(names).issubset(FORMATS):
        raise argparse.ArgumentTypeError("Choose comma-separated txt,json,srt,vtt")
    return names


def _options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--profile",
        default=PROFILE_DEFAULT,
        choices=sorted(PROFILE_PRESETS),
        help="Select a model and language for this recording (default: general)",
    )
    p.add_argument(
        "--mode", choices=["full", "chunked", "diarized"], help="Use diarized for meetings"
    )
    p.add_argument(
        "--model", help="Override the model (turbo, fluister, swivuriso or legacy Whisper)"
    )
    p.add_argument("--language", help="Language hint, e.g. en or af")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], help="Force a device instead of automatic selection"
    )
    p.add_argument("--offline", action="store_true", help="Require local model files")
    p.add_argument("--chunk-seconds", type=int, help="Chunk size in chunked mode, 1-30 seconds")
    p.add_argument("--sample-rate", type=int, default=16000, choices=[16000])
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--vad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Filter silence with faster-whisper",
    )
    p.add_argument("--beam-size", type=int, default=1, help="Number of faster-whisper search beams")
    p.add_argument(
        "--condition-on-previous-text",
        action="store_true",
        help="Carry previous text across faster-whisper windows",
    )
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--hf-token", help=argparse.SUPPRESS)
    p.add_argument("--hf-token-env", default="HUGGINGFACE_TOKEN")
    p.add_argument("--diarization-model", help="Community-1 or a local pyannote pipeline directory")
    p.add_argument(
        "--format",
        type=_formats,
        default=("txt",),
        metavar="FORMATS",
        help="Comma-separated txt,json,srt,vtt",
    )
    p.add_argument("--timestamps", action="store_true", help="Show times in plain text")
    p.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    p.add_argument("--no-progress", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transaudio", description="Transcribe locally with optional speaker labels."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("transcribe", help="Transcribe an audio or video file")
    one.add_argument("input_file", type=Path)
    one.add_argument(
        "-o", "--output", type=Path, help="Output file or base path for multiple formats"
    )
    _options(one)
    batch = commands.add_parser("batch", help="Transcribe a folder, skipping existing files")
    batch.add_argument("folder", type=Path)
    batch.add_argument("--output-dir", required=True, type=Path)
    batch.add_argument("--recursive", action="store_true")
    _options(batch)
    commands.add_parser("profiles", help="List recording profiles")
    commands.add_parser("doctor", help="Check the local environment and model cache")
    models = commands.add_parser("models", help="Inspect or prefetch verified model files")
    actions = models.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    get = actions.add_parser("download")
    get.add_argument("names", nargs="+", choices=sorted(MANIFEST))
    return parser


def _default_output_path(input_file: Path, output_file: Path | None) -> Path:
    return output_file if output_file is not None else input_file.with_suffix(".txt")


def _build_config(args: argparse.Namespace) -> RunConfig:
    preset = resolve_profile(args.profile)
    model = args.model or preset.model
    engine = preset.engine
    if args.model and engine == "faster-whisper":
        if model == "large-v3-turbo":
            model = "turbo"
        if model not in {"turbo", "fluister", "swivuriso"}:
            engine = "whisper"
    return RunConfig(
        mode=args.mode or preset.mode,
        model=model,
        engine=engine,
        language=args.language or preset.language,
        device=args.device,
        fp16=args.fp16,
        sample_rate=args.sample_rate,
        chunk_seconds=preset.chunk_seconds if args.chunk_seconds is None else args.chunk_seconds,
        diarization_model=args.diarization_model or preset.diarization_model,
        hf_token=args.hf_token or os.getenv(args.hf_token_env) or os.getenv("HF_TOKEN"),
        show_progress=not args.no_progress,
        offline=args.offline,
        vad=args.vad,
        beam_size=args.beam_size,
        condition_on_previous_text=args.condition_on_previous_text,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )


def _run_transcribe(args: argparse.Namespace, session: Session) -> int:
    source = args.input_file.expanduser()
    output = _default_output_path(source, args.output).expanduser()
    if len(args.format) == 1 and args.output:
        paths = {args.format[0]: output}
    else:
        base = output.with_suffix("") if output.suffix[1:].lower() in FORMATS else output
        paths = {f: base.with_name(f"{base.name}.{f}") for f in args.format}
    check_outputs(paths, source, args.overwrite)
    result = session.transcribe(source)
    write_outputs(result, paths, source, overwrite=args.overwrite, timestamps=args.timestamps)
    for path in paths.values():
        print(f"Transcription saved to: {path}")
    print(
        f"{result.model} on {result.device} | {result.duration_seconds:.1f}s audio | "
        f"{result.processing_seconds:.1f}s elapsed"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        if args.command == "profiles":
            for p in list_profiles():
                print(f"{p.key:14} {p.mode:9} {p.model:12} {p.description}")
            return 0
        if args.command == "doctor":
            return doctor()
        if args.command == "models":
            if args.action == "list":
                list_models()
            else:
                for name in args.names:
                    print(
                        resolve_model(
                            name,
                            offline=False,
                            token=os.getenv("HUGGINGFACE_TOKEN") or os.getenv("HF_TOKEN"),
                        )
                    )
            return 0
        session = Session(_build_config(args))
        if args.command == "transcribe":
            return _run_transcribe(args, session)
        summary = run_batch(
            session,
            args.folder.expanduser(),
            args.output_dir.expanduser(),
            args.format,
            recursive=args.recursive,
            overwrite=args.overwrite,
            timestamps=args.timestamps,
        )
        print(
            f"Completed {summary.completed} | Skipped {summary.skipped} | Failed {summary.failed}"
        )
        return int(bool(summary.failed))
    except KeyboardInterrupt:
        print("Interrupted. Completed outputs are preserved.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

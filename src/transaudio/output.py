"""Render text, JSON and subtitles from a single transcription."""

from __future__ import annotations

import html
import json
import os
import textwrap
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from .schema import Segment, Transcript

FORMATS = ("txt", "json", "srt", "vtt")


def timestamp(ms: int, separator: str = ".") -> str:
    seconds, fraction = divmod(max(ms, 0), 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    base = f"{hours:02}:{minute:02}:{sec:02}"
    return f"{base}{separator}{fraction:03}" if separator else base


def _cues(segment: Segment):
    if not segment.words:
        yield segment.start, segment.end, segment.text
        return
    text = ""
    start = end = segment.start
    for word in segment.words:
        if text and (
            word.end - start > 6 or len(text) + len(word.text) > 76 or word.start - end > 1
        ):
            yield start, end, text
            text = ""
        if not text:
            start = word.start
        text += word.text
        end = word.end
    if text:
        yield start, end, text


def subtitles(result: Transcript, fmt: str) -> str:
    srt = fmt == "srt"
    lines = [] if srt else ["WEBVTT", ""]
    previous_end = 0
    count = 0
    for segment in result.segments:
        for start, end, text in _cues(segment):
            text = " ".join(text.split())
            if not text:
                continue
            left = max(previous_end, round(start * 1000))
            right = max(left + 1, round(end * 1000))
            previous_end = right
            count += 1
            if srt:
                lines.append(str(count))
            sep = "," if srt else "."
            lines.append(f"{timestamp(left, sep)} --> {timestamp(right, sep)}")
            label = f"{segment.speaker}: " if segment.speaker else ""
            lines.extend(
                textwrap.wrap(
                    html.escape(label + text, quote=False),
                    width=42,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
            lines.append("")
    return "\n".join(lines) + "\n"


def render(result: Transcript, fmt: str, timestamps: bool = False) -> str:
    if fmt == "json":
        return (
            json.dumps(
                {"text": result.text, **asdict(result)},
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
            + "\n"
        )
    if fmt in {"srt", "vtt"}:
        return subtitles(result, fmt)
    if fmt != "txt":
        raise ValueError(f"Unsupported output format: {fmt}")
    if not timestamps and not any(s.speaker for s in result.segments):
        return result.text + "\n"
    lines = []
    for seg in result.segments:
        label = f"{seg.speaker}: " if seg.speaker else ""
        start = timestamp(round(seg.start * 1000), "")
        end = timestamp(round(seg.end * 1000), "")
        lines.append(f"[{start} -> {end}] {label}{seg.text}")
    return "\n".join(lines) + "\n"


def check_outputs(paths: dict[str, Path], source: Path, overwrite: bool) -> None:
    for target in paths.values():
        if target.resolve() == source.resolve() or (
            target.exists() and source.exists() and target.samefile(source)
        ):
            raise ValueError(f"Output would overwrite input: {target}")
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} exists. Use --overwrite to replace it.")


def write_outputs(
    result: Transcript,
    paths: dict[str, Path],
    source: Path,
    *,
    overwrite: bool,
    timestamps: bool = False,
) -> None:
    check_outputs(paths, source, overwrite)
    staged: dict[Path, Path] = {}
    try:
        for fmt, path in paths.items():
            path.parent.mkdir(exist_ok=True, parents=True)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=".transaudio-", delete=False
            ) as temp:
                staged[path] = Path(temp.name)
                temp.write(render(result, fmt, timestamps))
        for path, staging in staged.items():
            if overwrite:
                staging.replace(path)
            else:
                os.link(staging, path)
    finally:
        for temp_path in staged.values():
            temp_path.unlink(missing_ok=True)

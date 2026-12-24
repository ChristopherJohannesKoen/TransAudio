"""Deterministic folder processing with one model session per batch."""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .audio import SUPPORTED_EXTENSIONS
from .output import write_outputs
from .pipeline import Session


@dataclass
class BatchSummary:
    completed: int = 0
    skipped: int = 0
    failed: int = 0


def plan_outputs(folder: Path, destination: Path, formats: tuple[str, ...], recursive: bool):
    if not folder.is_dir():
        raise ValueError(f"Input directory not found: {folder}")
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    sources = sorted(
        (p for p in candidates if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file()),
        key=lambda p: (str(p).casefold(), str(p)),
    )
    bases = [destination / p.relative_to(folder).with_suffix("") for p in sources]
    counts = Counter(str(base).casefold() for base in bases)
    used: set[str] = set()
    for pos, source in enumerate(sources):
        base = bases[pos]
        if counts[str(base).casefold()] > 1:
            base = base.with_name(source.name)
        selected = base
        index = 2
        while str(selected).casefold() in used:
            selected = base.with_name(f"{base.name}-{index}")
            index += 1
        used.add(str(selected).casefold())
        yield source, {fmt: selected.with_name(f"{selected.name}.{fmt}") for fmt in formats}


def run_batch(
    session: Session,
    folder: Path,
    destination: Path,
    formats: tuple[str, ...],
    *,
    recursive: bool = False,
    overwrite: bool = False,
    timestamps: bool = False,
) -> BatchSummary:
    summary = BatchSummary()
    jobs = list(plan_outputs(folder, destination, formats, recursive))
    for index, (source, targets) in enumerate(jobs, 1):
        try:
            pending = {k: p for k, p in targets.items() if overwrite or not p.exists()}
            if not pending:
                summary.skipped += 1
                continue
            if session.config.show_progress:
                print(f"[{index}/{len(jobs)}] {source}", file=sys.stderr)
            result = session.transcribe(source)
            write_outputs(result, pending, source, overwrite=overwrite, timestamps=timestamps)
            summary.completed += 1
        except Exception as exc:
            print(f"Failed {source}: {exc}", file=sys.stderr)
            summary.failed += 1
    return summary

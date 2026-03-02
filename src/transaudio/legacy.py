"""Compatibility layer for legacy script names."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from .cli import main as cli_main


def run_legacy_profile(profile: str, argv: Sequence[str] | None = None) -> int:
    """Run the modern CLI using defaults mapped to a legacy script profile."""
    forwarded = list(argv if argv is not None else sys.argv[1:])
    return cli_main(["transcribe", "--profile", profile, *forwarded])

# ruff: noqa: E402, I001

"""Alias wrapper for the legacy AudioTrans3-2 profile."""

from _transaudio_bootstrap import ensure_src_on_path

ensure_src_on_path()

from transaudio.legacy import run_legacy_profile


if __name__ == "__main__":
    raise SystemExit(run_legacy_profile("legacy-3-2"))

# ruff: noqa: E402, I001

"""Legacy wrapper for AudioTrans3-0.py behavior."""

from _transaudio_bootstrap import ensure_src_on_path

ensure_src_on_path()

from transaudio.legacy import run_legacy_profile


if __name__ == "__main__":
    raise SystemExit(run_legacy_profile("legacy-3-0"))

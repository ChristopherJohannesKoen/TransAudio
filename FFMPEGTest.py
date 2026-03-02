# ruff: noqa: E402, I001

"""Legacy diagnostic wrapper for ffmpeg availability."""

from _transaudio_bootstrap import ensure_src_on_path

ensure_src_on_path()

from transaudio.diagnostics import ffmpeg_available


if __name__ == "__main__":
    if ffmpeg_available():
        print("ffmpeg is available.")
    else:
        print("ffmpeg is not available. Check installation and PATH.")

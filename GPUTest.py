# ruff: noqa: E402, I001

"""Legacy diagnostic wrapper for CUDA availability."""

from _transaudio_bootstrap import ensure_src_on_path

ensure_src_on_path()

from transaudio.diagnostics import cuda_available


if __name__ == "__main__":
    print(cuda_available())

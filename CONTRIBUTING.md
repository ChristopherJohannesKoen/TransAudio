# Contributing

Use Python 3.11 or 3.12. Install the lightweight checks with `uv sync --locked --extra dev`. Use `uv sync --locked --all-extras` for integration tests with FFmpeg, the GPU, legacy Whisper and meeting dependencies. Activate the resulting virtual environment.

1. Create a focused branch from `main`.
2. Keep model imports lazy, credentials out of logs and recordings outside Git.
3. Add regression tests for behaviour changes. Keep automated tests independent of model downloads and API access.
4. Run `pytest`, `ruff check .`, `ruff format --check .` and `mypy src`.
5. Run [the local benchmark](scripts/README.md) for recognition changes and report the model, hardware and test coverage.
6. Open a pull request documenting changes and checks.

Refresh `uv.lock` with `uv lock` after dependency changes. Model pins in `src/transaudio/models.json` must match the full upstream revision, Git blob IDs for regular files and SHA-256 digests for LFS files. Verify first use, cached offline use and corrupted-cache repair when updating them. Preserve the Python API and compatibility wrappers.

# Contributing

## Setup

```bash
python -m pip install -e .[dev]
```

If working on runtime transcription features:

```bash
python -m pip install -e .[transcribe]
```

If working on diarization features:

```bash
python -m pip install -e .[transcribe,diarization]
```

## Workflow

1. Create a branch from `main`.
2. Implement focused changes.
3. Run checks locally:
   - `pytest`
   - `ruff check .`
   - `ruff format --check .`
   - `mypy src`
4. Open a pull request with a clear summary and testing notes.

## Coding Guidelines

- Keep modules small and reusable.
- Avoid hard-coded local paths and secrets.
- Add tests for behavior changes when feasible.
- Maintain compatibility wrappers unless explicitly removing legacy support.

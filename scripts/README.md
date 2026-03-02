# Scripts

This directory contains optional helper scripts that wrap the main `transaudio` CLI.

- `legacy/`: preserves original historical script names and maps each one to a profile preset.
- `diagnostics/`: quick checks for local ffmpeg and CUDA availability.

Examples:

```bash
python scripts/legacy/AudioTrans.py input.wav -o transcript.txt
python scripts/diagnostics/FFMPEGTest.py
python scripts/diagnostics/GPUTest.py
```

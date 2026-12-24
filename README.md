# TransAudio 2.0

Transcribe audio and video on your computer. Choose a model per recording, label speakers in meetings and export plain text, word timings or subtitles. No paid transcription service is required. The first use of a model downloads its weights. Audio stays local.

## Quick start on Windows

Install Python 3.11, [uv](https://docs.astral.sh/uv/) and [FFmpeg](https://ffmpeg.org/download.html). Make sure `ffmpeg -version` works in PowerShell. From the repository root, run the following commands.

```powershell
uv sync --python 3.11 --locked --extra transcribe --extra gpu
.\.venv\Scripts\transaudio.exe doctor
.\.venv\Scripts\transaudio.exe transcribe "lecture.mp4"
```

The last command writes `lecture.txt` beside the recording. Use `.\.venv\Scripts\Activate.ps1` to run the shorter commands below. If activation is disabled, keep using the full executable path. A globally installed `transaudio` may still point to an earlier Python environment.

For meetings, benchmarks and the old Whisper scripts, install all optional dependencies in the same environment.

```powershell
uv sync --python 3.11 --locked --all-extras
```

On Linux, run the same uv commands and activate with `source .venv/bin/activate`. On a CPU-only machine, omit `--extra gpu` from the quick start. A pip installation in an activated Python 3.11 or 3.12 virtual environment also works with `python -m pip install -e ".[transcribe,gpu]"`. Use uv for the exact dependency versions in the lock file.

## Choose a recording profile

| Profile | Model | Intended input |
| --- | --- | --- |
| `general` (default) | [Whisper Large-v3 Turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) | General multilingual audio with automatic language detection |
| `english` | [Fluister Turbo](https://huggingface.co/digiphyte/fluister-turbo) | South African English, with an English hint |
| `afrikaans` | Fluister Turbo | Afrikaans, with an Afrikaans hint |
| `mixed` | Fluister Turbo | Afrikaans and English in one conversation, with an Afrikaans hint |
| `african` | [Swivuriso Turbo](https://huggingface.co/digiphyte/swivuriso-turbo) | isiZulu, isiXhosa, Sesotho, Setswana, Xitsonga, isiNdebele and Tshivenda |
| `modern` | Original Whisper Small | Original 30-second decoding path, requires the legacy extra |

Swivuriso is the [University of Pretoria DSFSI model](https://huggingface.co/dsfsi-anv/za-anv-multilingual-whisper-v3-turbo) converted to CTranslate2 by DigiPhyte. Its seven languages do not have matching Whisper codes. Omit `--language` for this profile. Its JSON language is null to avoid reporting a misleading label. Neither specialist profile covers Sepedi or siSwati. Profiles do not switch models within a recording.

```powershell
transaudio profiles
transaudio transcribe interview.mkv --profile afrikaans
transaudio transcribe conversation.wav --profile mixed --timestamps
transaudio transcribe recording.mp3 --profile african --format txt,json
transaudio transcribe video.mov --format txt,json,srt,vtt -o exports/video
transaudio transcribe lecture.m4a --language en --device cpu
```

Supported files include WAV, MP3, MP4, M4A, FLAC, OGG, WebM, MKV and MOV. FFmpeg reads the first audio stream and converts it to mono 16 kHz audio. Hardware speed, audio quality and language affect results. Review local names, numbers and overlapping speech.

## Meeting transcripts

Install the diarization extra along with transcription. Accept the [free Community-1 terms](https://huggingface.co/pyannote/speaker-diarization-community-1) using your own Hugging Face account. Run `hf auth login` with a read token for that account or set `HUGGINGFACE_TOKEN` in the environment. Keep the token out of scripts, logs and Git. A file named `.env` is not loaded automatically.

```powershell
transaudio transcribe meeting.mp4 --profile english --mode diarized --format txt,json
transaudio transcribe panel.wav --profile mixed --mode diarized --min-speakers 2 --max-speakers 5
```

The entire recording is transcribed first. Community-1 identifies turns from the same waveform, then each word is assigned to the speaker with the most overlap. A word with no matching turn is labelled `UNKNOWN`. Nearby words from the same speaker are grouped. Labels identify speakers within one recording and do not identify real people. The speaker step can use CPU when PyTorch lacks CUDA even if speech recognition runs on the GPU.

## Process a folder

```powershell
transaudio batch ./recordings --profile african --output-dir ./transcripts --recursive --format txt,json
```

One session handles files sequentially, reusing the selected model. Subdirectories are preserved with `--recursive`. Recordings with the same stem keep their media extension in the output name. Existing files are skipped during batch processing. A missing format is regenerated without replacing the others. Use `--overwrite` to replace outputs explicitly. Files finish independently and failures are listed. A failure returns exit status 1, while Ctrl+C returns 130. Run the same command again to resume.

## Outputs and tuning

- TXT is the default. Meeting text automatically includes times and speaker labels. Add `--timestamps` for ordinary recordings.
- JSON includes text, segments, word times in seconds, optional speaker labels, model, engine, device and processing duration. The original chunked Whisper path has segment timing only.
- SRT and VTT use the source timeline, including silence. Use `--format txt,json,srt,vtt` for all formats.
- For one format, `-o` is an exact file path. With multiple formats it supplies a shared base name. Single-file commands refuse to replace an existing file without `--overwrite`.
- Use `--no-vad` if quiet speech gets missed. The specialist models use Silero voice detection and align words within speech windows. General Turbo uses faster-whisper's long-form decoder.
- `--beam-size` defaults to 1. Increase it for a slower search. Enable `--condition-on-previous-text` for context between decoding windows. Disable progress with `--no-progress`.
- Automatic device selection prefers CUDA with INT8 and FP16. GPU failure triggers a warning and CPU INT8 retry. Explicit `--device cuda` fails if CUDA cannot run. `--no-fp16` selects INT8 without the explicit mixed precision request.

## Caching and troubleshooting

```powershell
transaudio doctor
transaudio models list
transaudio models download turbo fluister swivuriso
transaudio models download community-1
transaudio transcribe meeting.wav --offline --mode diarized
```

Model caching is automatic. The optional download commands prepare for offline use. General Turbo needs about 1.62 GB on disk, and each specialist about 0.82 GB. Pinned files are verified on load. Missing or damaged files are repaired online. Use `--offline` to require an existing copy. Model snapshots live under `~/.cache/transaudio` or `TRANSAUDIO_CACHE`. Legacy OpenAI Whisper uses its own cache. An incomplete OpenAI Turbo checkpoint does not affect the new engine.

If CUDA libraries are missing, check the NVIDIA driver, install the GPU extra and rerun `transaudio doctor`. On Linux, include the NVIDIA cuBLAS library directory in the dynamic loader search path if necessary. If a meeting model fails to load, check access, the installed diarization extra and FFmpeg shared libraries. The speaker pipeline receives decoded audio in memory.

## Python API and earlier scripts

```python
from transaudio import RunConfig, Session

session = Session(RunConfig(engine="faster-whisper", model="fluister", language="af", mode="full"))
result = session.transcribe("interview.wav")
print(result.text)
```

The existing `transcribe_file(input_file, output_file, RunConfig())` interface retains its original Whisper defaults. Install the legacy extra for these defaults or the original script names. `--profile modern` selects Whisper Small from the CLI. The original speaker profiles now use Community-1 and full-recording word alignment. See [script mappings and benchmark instructions](scripts/README.md) and [development checks](CONTRIBUTING.md). To run the previous release separately, check out commit `7362222` in a separate worktree and use its own environment.

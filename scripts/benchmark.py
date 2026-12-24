"""Score the fixed set of Google FLEURS test clips, on local models only."""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from pathlib import Path

import jiwer

from transaudio import RunConfig
from transaudio.pipeline import Session
from transaudio.profiles import resolve_profile

TARGETS = {
    "en_us": ("english", 8),
    "af_za": ("afrikaans", 20),
    "zu_za": ("african", 40),
    "xh_za": ("african", 55),
}


def normalize(text: str) -> str:
    chars = unicodedata.normalize("NFC", text).casefold()
    return " ".join(
        "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in chars).split()
    )


def samples(directory: Path):
    keys = json.loads(Path(__file__).with_name("fleurs-test.json").read_text())[directory.name]

    if (directory / "labels.json").exists():
        rows = json.loads((directory / "labels.json").read_text(encoding="utf8"))
        pairs = [(directory / key, rows[key][1]) for key in keys]
    else:
        with (directory / "test.tsv").open(encoding="utf8") as stream:
            refs = {
                row[1]: row[3] for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            }
        files = {p.name: p for p in directory.rglob("*.wav")}
        pairs = [(files[key], refs[key]) for key in keys]
    if len(pairs) != 10:
        raise ValueError(f"Expected 10 benchmark clips for {directory}")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    ok = True
    seconds = duration = 0.0
    for lang, (profile, limit) in TARGETS.items():
        preset = resolve_profile(profile)
        cfg = RunConfig(
            engine=preset.engine,
            model=preset.model,
            language=preset.language,
            mode=preset.mode,
            device=args.device,
            offline=True,
            show_progress=False,
        )
        session = Session(cfg)
        pairs = samples(args.root / lang)
        session.transcribe(pairs[0][0])
        refs = []
        hyps = []
        runtime = audio = 0.0
        for path, ref in pairs:
            result = session.transcribe(path)
            runtime += result.processing_seconds
            audio += result.duration_seconds
            refs.append(normalize(ref))
            hyps.append(normalize(result.text))
        wer = 100 * jiwer.wer(refs, hyps)
        cer = 100 * jiwer.cer(refs, hyps)
        print(
            f"{lang}  WER {wer:.2f}% (target <= {limit}%)  CER {cer:.2f}%  "
            f"{audio:.2f}s audio in {runtime:.2f}s",
            flush=True,
        )
        ok &= wer <= limit
        seconds += runtime
        duration += audio
        del session
    speed = duration / max(0.001, seconds)
    print(f"Warm throughput {speed:.2f}x real time")
    return int(not ok or (args.device == "cuda" and speed < 10))


if __name__ == "__main__":
    raise SystemExit(main())

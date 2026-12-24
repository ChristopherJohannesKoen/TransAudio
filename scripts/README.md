# Scripts and local verification

Activate the Python 3.11 environment after `uv sync --locked --all-extras`.

## Earlier scripts

| Script under `scripts/legacy` | Profile | Original recognizer |
| --- | --- | --- |
| `AudioTrans.py` | `legacy-1` | Small, full |
| `AudioTrans2-0.py` | `legacy-2-0` | Large, chunked |
| `AudioTrans2-1.py` | `legacy-2-1` | Large, chunked |
| `AudioTrans3-0.py` | `legacy-3-0` | Small, speaker labels |
| `AudioTrans3-1.py` | `legacy-3-1` | Small, speaker labels |
| `AudioTrans3-2.py` and `AusioTrans3-2.py` | `legacy-3-2` | Medium, speaker labels |

Run `python scripts/legacy/AudioTrans.py interview.wav`. Speaker profiles need Community-1 access. `transaudio doctor` checks the main runtime. The old `scripts/diagnostics/GPUTest.py` checks PyTorch CUDA only. CTranslate2 can use a GPU even with a CPU build of PyTorch.

## Accuracy benchmark

Use [Google FLEURS](https://huggingface.co/datasets/google/fleurs) test audio and labels for `en_us`, `af_za`, `zu_za` and `xh_za`. Place each language's `test.tsv` and extracted test WAVs under `<corpus>/<language>/`. Only the 40 filenames in [fleurs-test.json](fleurs-test.json) are needed. Do not commit recordings or labels.

```powershell
transaudio models download fluister swivuriso
python scripts/benchmark.py D:/datasets/fleurs
```

The benchmark loads the same profiles as the CLI, warms up once per language and runs entirely offline. The GPU targets are at least 10× real time overall and maximum word error rates of 8% for US English, 20% for Afrikaans, 40% for isiZulu and 55% for isiXhosa. The exit code is nonzero if a target fails. Pass `--device cpu` to check accuracy without the GPU speed requirement. The script case-folds, normalizes Unicode to NFC, replaces punctuation and symbols with spaces and collapses whitespace before scoring word and character errors.

These short read-speech clips do not establish performance on spontaneous speech or speaker separation. For a release test, use consented local recordings to verify code-switching, local names, noise, overlapping speakers, speaker labels on turns over 30 seconds and timestamps near the end of a long file. Verify that a warmed cache works with networking disabled.

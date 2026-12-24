import json
from unittest.mock import Mock

import pytest

from transaudio import RunConfig, Segment, Transcript, Word, cli
from transaudio.batch import BatchSummary, plan_outputs, run_batch
from transaudio.output import FORMATS, render, write_outputs


def sample():
    words = [Word(0.123, 1, "Bêre", "B"), Word(1, 2, " dit.", "B")]
    return Transcript(
        [Segment(0.123, 2, "Bêre dit.", words, "B")],
        "af",
        "fluister",
        "cuda",
        3,
        "faster-whisper",
        1,
    )


def test_all_formats_and_word_metadata():
    item = sample()
    assert render(item, "txt") == "[00:00:00 -> 00:00:02] B: Bêre dit.\n"
    data = json.loads(render(item, "json"))
    assert data["text"] == "Bêre dit."
    assert data["segments"][0]["words"][1]["speaker"] == "B"
    assert data["device"] == "cuda"
    assert render(item, "srt").startswith("1\n00:00:00,123 --> 00:00:02,000\nB: Bêre dit.")
    assert render(item, "vtt").startswith("WEBVTT\n\n00:00:00.123 --> 00:00:02.000")
    item.segments.append(Segment(1.5, 2.5, "new"))
    assert "00:00:02,000 --> 00:00:02,500" in render(item, "srt")
    item.segments = []
    assert render(item, "vtt") == "WEBVTT\n\n"
    assert render(item, "txt").strip() == ""


def test_staged_writes_do_not_replace_on_render_failure(tmp_path, monkeypatch):
    path = tmp_path / "a.txt"
    path.write_text("keep")
    paths = {"txt": path, "json": tmp_path / "a.json"}
    with pytest.raises(FileExistsError):
        write_outputs(sample(), paths, tmp_path / "a.wav", overwrite=False)
    monkeypatch.setattr(
        "transaudio.output.render", Mock(side_effect=["replacement", KeyboardInterrupt])
    )
    with pytest.raises(KeyboardInterrupt):
        write_outputs(sample(), paths, tmp_path / "a.wav", overwrite=True)
    assert path.read_text() == "keep"
    assert list(tmp_path.iterdir()) == [path]


def test_batch_continues_and_resumes(tmp_path):
    src = tmp_path / "input"
    out = tmp_path / "output"
    (src / "inner").mkdir(parents=True)
    for file in ["first.wav", "first.MKV", "broken.mp3", "inner/one.mov", "ignore.png"]:
        (src / file).touch()
    session = Mock(config=RunConfig(show_progress=False))
    session.transcribe.side_effect = [ValueError("no audio"), sample(), sample(), sample()]
    assert run_batch(session, src, out, FORMATS, recursive=True) == BatchSummary(3, 0, 1)
    assert (out / "first.MKV.txt").is_file()
    assert (out / "first.wav.srt").is_file()
    assert (out / "inner/one.json").is_file()
    assert len(list(out.rglob("*.vtt"))) == 3
    (out / "inner/one.txt").write_text("reviewed")
    (out / "inner/one.json").unlink()
    session.transcribe.side_effect = None
    session.transcribe.return_value = sample()
    assert run_batch(session, src, out, FORMATS, recursive=True) == BatchSummary(2, 2, 0)
    assert (out / "inner/one.txt").read_text() == "reviewed"
    assert run_batch(session, src, out, FORMATS, recursive=True) == BatchSummary(0, 4, 0)
    assert run_batch(session, src, out, FORMATS, overwrite=True) == BatchSummary(3, 0, 0)


def test_duplicate_stems_and_double_extensions(tmp_path):
    for name in ["clip.wav", "clip.mp3", "clip.mp3.mp4"]:
        (tmp_path / name).touch()
    jobs = list(plan_outputs(tmp_path, tmp_path, ("txt",), False))
    assert len({job["txt"] for _, job in jobs}) == 3


def test_command_writes_four_files_and_protects_input(monkeypatch, tmp_path):
    source = tmp_path / "movie.mkv"
    source.touch()
    monkeypatch.setattr(cli.Session, "transcribe", Mock(return_value=sample()))
    args = ["transcribe", str(source), "--format", "txt,json,srt,vtt"]
    assert cli.main(args) == 0
    for fmt in FORMATS:
        assert source.with_suffix("." + fmt).exists()
    assert cli.main(args) == 1
    assert cli.main(args + ["--overwrite"]) == 0
    assert cli.main(["transcribe", str(source), "-o", str(source), "--overwrite"]) == 1
    assert source.read_bytes() == b""


def test_batch_keyboard_interrupt_returns_130(monkeypatch, tmp_path):
    (tmp_path / "a.webm").touch()
    monkeypatch.setattr(cli.Session, "transcribe", Mock(side_effect=KeyboardInterrupt))
    assert cli.main(["batch", str(tmp_path), "--output-dir", str(tmp_path)]) == 130
    assert not list(tmp_path.glob("*.txt"))

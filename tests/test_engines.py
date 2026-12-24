from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from transaudio import RunConfig, Session, engines, pipeline
from transaudio.engines import Recognizer, fast_segments, speech_windows


def result(text="first", start=0, end=1):
    return SimpleNamespace(
        start=start, end=end, text=text, words=[SimpleNamespace(start=start, end=end, word=text)]
    )


def settings(**kwargs):
    return RunConfig(engine="faster-whisper", model="swivuriso", show_progress=False, **kwargs)


def test_late_gpu_failure_restarts_on_cpu_only_once(monkeypatch, capsys):
    monkeypatch.setattr(engines, "resolve_model", lambda *a, **kw: Path("cache"))
    calls = []

    def load(config, device, path):
        calls.append(device)
        return device

    def decode(model, audio, config):
        if model == "cuda":
            raise RuntimeError("CUDA out of memory")
        return [], None

    monkeypatch.setattr(engines, "load_fast", load)
    monkeypatch.setattr(engines, "fast_segments", decode)
    r = Recognizer(settings())
    r.decode([1])
    r.decode([1])
    assert calls == ["cuda", "cpu"]
    assert "Retrying on CPU" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="Requested CUDA"):
        Recognizer(settings(device="cuda")).decode([1])


def test_cpu_and_cuda_precision(monkeypatch):
    cuda = Mock()
    monkeypatch.setattr(engines, "check_cuda", cuda)
    module = Mock()
    monkeypatch.setattr(engines, "require_dependency", lambda *args: module)
    for device, precision in [("cpu", "int8"), ("cuda", "int8_float16")]:
        engines.load_fast(settings(), device, Path("model"))
        module.WhisperModel.assert_called_with(
            "model", device=device, compute_type=precision, local_files_only=True
        )
    cuda.assert_called_once()


def test_vad_preserves_short_clip_and_timeline(monkeypatch):
    vad = Mock()
    monkeypatch.setattr(engines, "require_dependency", lambda *args: vad)
    vad.get_speech_timestamps.return_value = []
    assert speech_windows(range(16000), settings()) == []
    vad.get_speech_timestamps.return_value = [{"start": 2000, "end": 10000}]
    assert speech_windows(range(16000), settings()) == [(0, 16000)]
    vad.get_speech_timestamps.return_value = [
        {"start": 16000, "end": 48000},
        {"start": 51000, "end": 80000},
        {"start": 560000, "end": 576000},
    ]
    assert speech_windows(range(580000), settings()) == [(16000, 80000), (560000, 576000)]


def test_swivuriso_one_emission_per_window(monkeypatch):
    monkeypatch.setattr(engines, "speech_windows", lambda *a: [(0, 16000), (560000, 576000)])

    def stream():
        yield result()
        raise AssertionError("re-decoded trailing silence")

    model = Mock()
    model.transcribe.side_effect = lambda *a, **kw: (stream(), SimpleNamespace(language="en"))
    segments, language = fast_segments(model, range(576000), settings())
    assert language is None
    assert [s.words[0].start for s in segments] == [0, 35]
    assert model.transcribe.call_count == 2
    kwargs = model.transcribe.call_args.kwargs
    assert kwargs["word_timestamps"] and kwargs["without_timestamps"]
    assert kwargs["language"] is None


def test_no_vad_covers_tail_and_keeps_context():
    cfg = settings(vad=False, condition_on_previous_text=True)
    assert speech_windows(range(65 * 16000), cfg) == [
        (0, 480000),
        (480000, 960000),
        (960000, 1040000),
    ]
    model = Mock()
    model.transcribe.side_effect = lambda *a, **kw: (iter([result()]), None)
    out, _ = fast_segments(model, range(65 * 16000), cfg)
    assert [s.start for s in out] == [0, 30, 60]
    assert model.transcribe.call_args.kwargs["initial_prompt"] == "first"


def test_general_stream_does_not_truncate(monkeypatch, tmp_path):
    path = tmp_path / "a.mp4"
    path.touch()
    monkeypatch.setattr(pipeline, "load_audio_ffmpeg", lambda *a, **kw: range(90 * 16000))
    monkeypatch.setattr(engines, "resolve_model", lambda *a, **kw: tmp_path)
    model = Mock()
    model.transcribe.side_effect = lambda *a, **kw: (
        iter([result(), result("last", 65, 66)]),
        SimpleNamespace(language="af"),
    )
    load = Mock(return_value=model)
    monkeypatch.setattr(engines, "load_fast", load)
    session = Session(RunConfig(model="turbo", engine="faster-whisper", mode="full", device="cpu"))
    for _ in range(2):
        transcript = session.transcribe(path)
        assert transcript.text == "first last"
        assert transcript.language == "af"
        assert transcript.duration_seconds == 90
        assert model.transcribe.call_args.kwargs["vad_filter"]
    load.assert_called_once()


def test_offline_whisper_never_downloads_missing_file(monkeypatch, tmp_path):
    whisper = Mock()
    whisper._MODELS = {"small": "https://host/sha/small.pt"}
    monkeypatch.setattr(engines, "require_dependency", lambda *a: whisper)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="Offline"):
        engines.load_legacy(RunConfig(offline=True), "cpu")
    whisper.load_model.assert_not_called()


def test_legacy_chunk_model_dimensions(monkeypatch):
    whisper = Mock()
    whisper.decode.return_value.text = " test "
    monkeypatch.setattr(engines, "require_dependency", lambda *a: whisper)
    model = SimpleNamespace(dims=SimpleNamespace(n_mels=128))
    parts, _ = engines.legacy_segments(
        model, range(31 * 16000), RunConfig(show_progress=False), "cpu"
    )
    assert [p.text for p in parts] == ["test", "test"]
    assert parts[-1].end == 31
    assert whisper.log_mel_spectrogram.call_args.kwargs["n_mels"] == 128


def test_general_restores_segments_separated_by_silence():
    source = result("A B", 1, 3502)
    source.words = [
        SimpleNamespace(start=1, end=2, word="A"),
        SimpleNamespace(start=3501, end=3502, word=" B"),
    ]
    model = Mock()
    model.transcribe.return_value = (iter([source]), SimpleNamespace(language="en"))
    cfg = RunConfig(engine="faster-whisper", model="turbo", mode="full")
    segments, _ = fast_segments(model, range(3600 * 16000), cfg)
    assert [(s.start, s.end, s.text) for s in segments] == [(1, 2, "A"), (3501, 3502, "B")]


def test_gpu_retry_does_not_hide_audio_failures(monkeypatch):
    monkeypatch.setattr(engines, "resolve_model", lambda *a, **kw: Path("local"))
    load = Mock(side_effect=ValueError("invalid vocabulary"))
    monkeypatch.setattr(engines, "load_fast", load)
    with pytest.raises(ValueError, match="vocabulary"):
        Recognizer(settings()).decode([1])
    load.assert_called_once()

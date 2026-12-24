from types import SimpleNamespace
from unittest.mock import Mock

from transaudio import RunConfig, Segment, Session, Word, pipeline, speakers
from transaudio.speakers import SpeakerPipeline, assign_speakers


def test_maximum_overlap_unknown_and_long_speech():
    speech = [Word(i, i + 1, f" w{i}") for i in range(65)]
    speech.append(Word(70, 71, " end"))
    segments = assign_speakers([Segment(0, 71, "", speech)], [(0, 35.2, "A"), (35.2, 65, "B")])
    assert [s.speaker for s in segments] == ["A", "B", "UNKNOWN"]
    assert len(segments[0].words) == 35
    assert segments[1].text.startswith("w35 w36")
    assert segments[1].end == 65
    assert segments[-1].text == "end"
    assert [w for s in segments for w in s.words] == speech


def test_missing_word_times_and_no_speaker_detection():
    output = assign_speakers([Segment(0, 2, "One"), Segment(2, 3, "two")], [])
    assert output[0].text == "One two"
    assert output[0].speaker == "UNKNOWN"


def test_community_pipeline_uses_local_audio_and_limits(monkeypatch, tmp_path):
    cfg = RunConfig(mode="diarized", offline=True, min_speakers=2, max_speakers=4)
    resolve = Mock(return_value=tmp_path)
    monkeypatch.setattr(speakers, "resolve_model", resolve)
    modules = {"torch": Mock(), "pyannote.audio": Mock()}
    monkeypatch.setattr(speakers, "require_dependency", lambda name, *_: modules[name])
    pyannote = modules["pyannote.audio"].Pipeline
    model = pyannote.from_pretrained.return_value
    turn = SimpleNamespace(start=1, end=70)
    model.return_value.exclusive_speaker_diarization.itertracks.return_value = [(turn, 0, "A")]
    diarizer = SpeakerPipeline(cfg)
    assert diarizer.identify([1], "cpu") == [(1, 70, "A")]
    pyannote.from_pretrained.assert_called_once_with(str(tmp_path.resolve()))
    assert model.call_args.kwargs == {"min_speakers": 2, "max_speakers": 4}
    assert model.call_args.args[0]["sample_rate"] == 16000
    assert resolve.call_args.kwargs["offline"]


def test_full_file_then_diarize_reusing_models(monkeypatch, tmp_path):
    source = tmp_path / "meeting.m4a"
    source.touch()
    audio = range(70 * 16000)
    monkeypatch.setattr(pipeline, "load_audio_ffmpeg", lambda *a, **kw: audio)
    asr = Mock(device="cuda", fast=True)
    asr.decode.return_value = (
        [Segment(0, 70, "hi again", [Word(1, 2, "hi"), Word(68, 69, " again")])],
        "en",
    )
    diarizer = Mock()
    diarizer.identify.return_value = [(0, 70, "A")]
    maker = Mock(return_value=diarizer)
    monkeypatch.setattr(pipeline, "SpeakerPipeline", maker)
    monkeypatch.setattr(pipeline, "Recognizer", lambda cfg: asr)
    session = Session(RunConfig(mode="diarized"))
    for _ in range(2):
        result = session.transcribe(source)
        assert result.text == "hi again"
        assert result.segments[-1].speaker == "A"
        assert result.segments[-1].end == 69
    maker.assert_called_once()
    assert asr.decode.call_count == 2
    assert asr.decode.call_args.args[0] is audio
    asr.model.model.unload_model.assert_called_with(to_cpu=True)
    assert asr.model.model.load_model.call_count == 2

from pathlib import Path

from transaudio.cli import _build_config, _default_output_path, build_parser


def test_default_output_path() -> None:
    output = _default_output_path(Path("input.wav"), None)
    assert output == Path("input.txt")


def test_profile_override_mode_and_chunk_seconds() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "transcribe",
            "audio.wav",
            "--profile",
            "legacy-1",
            "--mode",
            "chunked",
            "--chunk-seconds",
            "12",
        ]
    )

    config = _build_config(args)
    assert config.mode == "chunked"
    assert config.model == "small"
    assert config.chunk_seconds == 12


def test_hf_token_fallback_from_env(monkeypatch) -> None:
    parser = build_parser()
    monkeypatch.setenv("HUGGINGFACE_TOKEN", "hf_test")
    args = parser.parse_args(["transcribe", "audio.wav", "--profile", "legacy-3-2"])

    config = _build_config(args)
    assert config.hf_token == "hf_test"


def test_profiles_command_parse() -> None:
    parser = build_parser()
    args = parser.parse_args(["profiles"])
    assert args.command == "profiles"


def test_default_and_specialist_profiles():
    for profile, expected in {
        "general": ("turbo", None),
        "english": ("fluister", "en"),
        "afrikaans": ("fluister", "af"),
        "mixed": ("fluister", "af"),
        "african": ("swivuriso", None),
    }.items():
        arguments = ["transcribe", "recording.mov", "--offline"]
        if profile != "general":
            arguments.extend(["--profile", profile])
        cfg = _build_config(build_parser().parse_args(arguments))
        cfg.validate()
        assert (cfg.model, cfg.language) == expected
        assert cfg.engine == "faster-whisper" and cfg.offline


def test_incompatible_language_and_counts():
    import pytest

    for opts in [
        ["--profile", "african", "--language", "zu"],
        ["--min-speakers", "2"],
        ["--mode", "diarized", "--min-speakers", "3", "--max-speakers", "2"],
        ["--chunk-seconds", "0"],
    ]:
        with pytest.raises(ValueError):
            _build_config(build_parser().parse_args(["transcribe", "a.wav", *opts])).validate()


def test_legacy_wrapper_still_forwards_options(monkeypatch):
    from transaudio import legacy

    forwarded = []
    monkeypatch.setattr(legacy, "cli_main", lambda argv: forwarded.extend(argv) or 0)
    assert legacy.run_legacy_profile("legacy-3-2", ["a.mp3", "-o", "captions.txt"]) == 0
    cfg = _build_config(build_parser().parse_args(forwarded))
    assert (cfg.engine, cfg.mode, cfg.model) == ("whisper", "diarized", "medium")


def test_profiles_and_doctor_need_no_model_downloads(monkeypatch, capsys, tmp_path):
    from transaudio import cli, diagnostics

    monkeypatch.setenv("TRANSAUDIO_CACHE", str(tmp_path))
    monkeypatch.setattr(diagnostics, "check_cuda", lambda: None)
    monkeypatch.setattr(diagnostics, "ffmpeg_available", lambda: True)
    monkeypatch.setattr(diagnostics, "version", lambda name: "test")
    for command in [["models", "list"], ["profiles"], ["doctor"]]:
        assert cli.main(command) == 0
    assert "swivuriso" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())

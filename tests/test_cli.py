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

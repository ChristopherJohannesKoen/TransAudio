from transaudio.audio import SUPPORTED_EXTENSIONS


def test_mkv_video_files_are_supported() -> None:
    assert ".mkv" in SUPPORTED_EXTENSIONS


def test_mov_video_files_are_supported() -> None:
    assert ".mov" in SUPPORTED_EXTENSIONS

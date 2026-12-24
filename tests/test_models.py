import hashlib
from unittest.mock import Mock

import pytest

from transaudio import models


@pytest.fixture()
def cache(monkeypatch, tmp_path):
    meta = {
        "revision": "pinned",
        "repo": "repo/model",
        "files": {"model.bin": hashlib.sha256(b"weights").hexdigest()},
    }
    monkeypatch.setitem(models.MANIFEST, "demo", meta)
    monkeypatch.setenv("TRANSAUDIO_CACHE", str(tmp_path))
    hub = Mock()
    monkeypatch.setattr(models, "require_dependency", lambda *a: hub)
    return hub


def test_verified_model_download_and_repair(cache):
    def download(local_dir, filename, **kwargs):
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / filename).write_bytes(b"weights")

    cache.hf_hub_download.side_effect = download
    assert models.status("demo") == "missing"
    path = models.resolve_model("demo", offline=False, token="secret")
    assert models.status("demo") == "ready"
    assert cache.hf_hub_download.call_args.kwargs["revision"] == "pinned"
    assert cache.hf_hub_download.call_args.kwargs["token"] is False
    assert models.resolve_model("demo", offline=True) == path
    assert models.resolve_model("demo", offline=False) == path
    cache.hf_hub_download.assert_called_once()
    (path / "model.bin").write_bytes(b"partial")
    assert models.status("demo") == "corrupt"
    with pytest.raises(RuntimeError, match="Offline"):
        models.resolve_model("demo", offline=True)
    models.resolve_model("demo", offline=False)
    assert cache.hf_hub_download.call_args.kwargs["force_download"]


def test_offline_and_checksum_failure(cache):
    with pytest.raises(RuntimeError, match="Offline"):
        models.resolve_model("demo", offline=True)
    cache.hf_hub_download.assert_not_called()
    with pytest.raises(RuntimeError, match="Checksum"):
        models.resolve_model("demo", offline=False)


def test_gated_error_does_not_expose_token(cache):
    cache.hf_hub_download.side_effect = RuntimeError("secret")
    with pytest.raises(RuntimeError, match="Accept access") as e:
        models.resolve_model("community-1", offline=False, token="secret")
    assert "secret" not in str(e.value)

import threading

import pytest

from speaker_transcribe import model_downloads, storage
from speaker_transcribe.catalog import ENGINES
from speaker_transcribe.guide import estimated_bytes
from speaker_transcribe.hub import repo_in_cache


@pytest.fixture
def cache(tmp_path, monkeypatch):
    from huggingface_hub import scan_cache_dir

    monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda: scan_cache_dir(tmp_path / "hub"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GIGAAM_CACHE_DIR", str(tmp_path / "gigaam"))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(model_downloads, "_TASKS", {})
    root = tmp_path / "hub" / "models--Systran--faster-whisper-small"
    (root / "blobs").mkdir(parents=True)
    (root / "snapshots" / "abc").mkdir(parents=True)
    return root


def test_catalog_sizes():
    for key, engine in ENGINES.items():
        for model in engine.models:
            assert estimated_bytes(key, model) > 0
    assert estimated_bytes("whisper", "distil-large-v3.5") == 1_520_000_000
    assert estimated_bytes("nemotron", "nvidia/Nemotron-3-Diarization") == 397_000_000


def test_partial_is_separate_and_links_not_counted_twice(cache, tmp_path):
    blob = cache / "blobs" / "abcdef"
    blob.write_bytes(b"model")
    snapshot = cache / "snapshots" / "abc"
    (snapshot / "config.json").write_bytes(b"{}")
    assert not repo_in_cache("Systran/faster-whisper-small")
    (snapshot / "model.bin").symlink_to(blob)
    assert repo_in_cache("Systran/faster-whisper-small")
    part = cache / "blobs" / "x.incomplete"
    part.write_bytes(b"abc")
    previews = tmp_path / "static"
    model, partial = storage.inventory(previews)
    assert model.size == 7 and partial.size == 3
    storage.remove([partial], previews)
    assert not part.exists() and blob.exists()
    storage.remove([model], previews)
    assert not blob.exists() and not storage.inventory(previews)
    assert not repo_in_cache("Systran/faster-whisper-small")


def test_only_known_files(cache, tmp_path):
    giga = tmp_path / "gigaam"
    giga.mkdir()
    for name in ("v4_ctc.ckpt", "v4_ctc.ckpt.xyz.partial", "unrelated.partial"):
        (giga / name).write_bytes(b"x")
    preview = tmp_path / "preview_0123456789abcdef.mp3"
    preview.write_bytes(b"preview")
    original = tmp_path / "recording.wav"
    original.write_bytes(b"audio")
    (cache / "blobs" / "bad.incomplete").symlink_to(original)
    (cache / "snapshots" / "link").symlink_to(tmp_path, target_is_directory=True)
    other = cache.parent / "models--org--other"
    other.mkdir()
    (other / "unknown").touch()
    items = storage.inventory(tmp_path)
    assert len(items) == 3
    storage.remove(items, tmp_path)
    assert not preview.exists()
    assert original.read_bytes() == b"audio"
    assert (other / "unknown").exists()
    assert (giga / "unrelated.partial").exists()


def test_refuse_changed_or_active(cache, tmp_path):
    file = cache / "blobs" / "file.incomplete"
    file.write_bytes(b"x")
    items = storage.inventory(tmp_path)
    file.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="changed"):
        storage.remove(items, tmp_path)
    model_downloads._TASKS["test"] = model_downloads.ModelDownloadTask(
        "whisper", "small", "mlx", done=threading.Event()
    )
    with pytest.raises(RuntimeError, match="progress"):
        storage.remove(storage.inventory(tmp_path), tmp_path)
    assert file.exists()


def test_storage_confirmation(cache, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from speaker_transcribe.ui import media

    monkeypatch.setattr(media, "STATIC_DIR", tmp_path / "static")
    part = cache / "blobs" / "x.incomplete"
    part.write_bytes(b"unfinished")
    app = AppTest.from_string(
        "from speaker_transcribe.ui.storage import open_storage\nopen_storage()"
    ).run()
    assert not app.exception
    app.checkbox[0].check().run()
    assert app.button[0].disabled and part.exists()
    app.checkbox[1].check().run()
    app.button[0].click().run()
    assert not app.exception and not part.exists()


def test_offline_size_and_guide(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from speaker_transcribe.ui import sidebar

    monkeypatch.setattr(sidebar, "download_size", lambda *args: None)
    monkeypatch.setattr(sidebar, "model_is_cached", lambda *args: False)
    app = AppTest.from_string(
        """
import streamlit as st
from speaker_transcribe.ui.sidebar import _model_download
from speaker_transcribe.ui.guide import open_guide
st.session_state.ui_language="RU"
_model_download("whisper","distil-large-v3.5","mlx",True)
open_guide("ru")
""",
        default_timeout=15,
    ).run()
    assert not app.exception
    assert "≈ 1,5 ГБ" in app.info[0].value
    assert "Диск и память" in [tab.label for tab in app.tabs]
    assert "9,62 ГиБ" in app.dataframe[0].value.to_string()

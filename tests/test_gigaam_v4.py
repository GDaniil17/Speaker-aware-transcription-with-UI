"""v4 uses the official API, formatted head and absolute word timestamps."""

import io
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from speaker_transcribe import gigaam_v4, model_downloads
from speaker_transcribe.config import Settings
from speaker_transcribe.engines import gigaam


def test_sdk_finds_bundled_ffmpeg_without_a_system_install(monkeypatch):
    executable = gigaam.get_ffmpeg()
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(gigaam, "get_ffmpeg", lambda: executable)
    runtime = gigaam._ffmpeg_runtime.__wrapped__()
    try:
        assert shutil.which("ffmpeg")
        found = shutil.which("ffmpeg")
        if not os.path.samefile(found, executable):  # Windows copy fallback
            assert Path(found).read_bytes() == Path(executable).read_bytes()
    finally:
        runtime.cleanup()


@pytest.mark.parametrize("decoder", ["rnnt", "ctc"])
def test_v4_uses_e2e_head_and_offsets_words_for_speaker_attribution(monkeypatch, tmp_path, decoder):
    calls = []
    words = [
        SimpleNamespace(start=0.2, end=1.0, text="Привет,"),
        SimpleNamespace(start=1.2, end=2.0, text="мир!"),
    ]

    def transcribe(path, **kwargs):
        calls.append(kwargs)
        return {
            "raw": SimpleNamespace(text="не тот текст", words=[]),
            "e2e": SimpleNamespace(text="Привет, мир!", words=words),
        }

    def load_model(name, **kwargs):
        assert name == f"v4_{decoder}"
        assert kwargs["device"] == "cpu"
        return SimpleNamespace(transcribe=transcribe)

    monkeypatch.setitem(sys.modules, "gigaam", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(gigaam, "module_available", lambda _: True)
    monkeypatch.setattr(gigaam, "cached_model", lambda key, build: build())
    monkeypatch.setattr(gigaam_v4, "download_model", lambda *a: None)
    monkeypatch.setattr(gigaam, "ensure_repo_downloaded", lambda *a: None)
    monkeypatch.setattr(gigaam, "read_wav_samples", lambda _: None)
    monkeypatch.setattr(gigaam, "speech_pieces", lambda _: [(160000, 208000)])
    monkeypatch.setattr(gigaam, "slice_wav", lambda *a: None)
    settings = Settings(engine="gigaam", whisper_model=f"gigaam-v4-{decoder}", language="ru")
    diar = [
        {"start": 10, "end": 11.1, "speaker": "S0"},
        {"start": 11.1, "end": 13, "speaker": "S1"},
    ]
    rows = list(
        gigaam.transcribe(tmp_path / "test.wav", settings, diar, {"S0": "A", "S1": "B"}, None)
    )
    assert [(r.start, r.end, r.text) for r in rows] == [
        (10.2, 11.0, "Привет,"),
        (11.2, 12.0, "мир!"),
    ]
    assert calls == [{"word_timestamps": True, "language": "ru"}]


@pytest.mark.parametrize("truncated", [False, True])
def test_download_is_atomic_and_rejects_truncated_weights(monkeypatch, tmp_path, truncated):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setenv("GIGAAM_CACHE_DIR", str(tmp_path))
    response = io.BytesIO(b"weights")
    response.headers = {"Content-Length": "99" if truncated else "7"}
    monkeypatch.setattr(gigaam_v4.urllib.request, "urlopen", lambda *a, **k: response)
    if truncated:
        with pytest.raises(OSError, match="Incomplete download"):
            gigaam_v4.download_model("gigaam-v4-ctc")
        assert not gigaam_v4.model_is_cached("gigaam-v4-ctc")
    else:
        gigaam_v4.download_model("gigaam-v4-ctc")
        assert gigaam_v4.model_is_cached("gigaam-v4-ctc")
        assert (tmp_path / "v4_ctc.ckpt").read_bytes() == b"weights"
    assert not list(tmp_path.glob("*.partial"))


def test_v4_download_cache_size_and_progress_include_vad(monkeypatch, tmp_path):
    monkeypatch.setenv("GIGAAM_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(gigaam_v4, "_file_size", lambda _: 100)
    monkeypatch.setattr(model_downloads, "repo_files_cached", lambda *a: True)
    assert not model_downloads.model_is_cached("gigaam", "gigaam-v4-ctc")
    assert model_downloads.download_size("gigaam", "gigaam-v4-ctc") == 100

    def download(model, progress):
        (tmp_path / "v4_ctc.ckpt").write_bytes(b"weights")
        progress("Downloading model", 1.0, 0.0)

    monkeypatch.setattr(gigaam_v4, "download_model", download)
    monkeypatch.setattr(model_downloads, "ensure_repo_downloaded", lambda *a: None)
    fractions = []
    model_downloads.download_model(
        "gigaam", "gigaam-v4-ctc", on_progress=lambda stage, frac, eta: fractions.append(frac)
    )
    assert model_downloads.model_is_cached("gigaam", "gigaam-v4-ctc")
    assert model_downloads.download_size("gigaam", "gigaam-v4-ctc") == 0
    assert fractions == [0.5, 1.0]

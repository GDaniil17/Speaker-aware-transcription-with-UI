"""v4 uses the official API, formatted head and absolute word timestamps."""

import io
import sys
from types import SimpleNamespace

import pytest

from speaker_transcribe import gigaam_v4, model_downloads
from speaker_transcribe.config import Settings
from speaker_transcribe.engines import gigaam


def test_parallel_results_preserve_order_despite_out_of_order_completion():
    from threading import Event

    second_done = Event()
    completed = []

    def decode(index):
        if index == 0:
            assert second_done.wait(5)
        completed.append(index)
        if index == 1:
            second_done.set()
        return index

    assert list(gigaam._ordered_decode(decode, range(20), 2)) == list(range(20))
    assert completed.index(1) < completed.index(0)


@pytest.mark.parametrize("fail", [False, True])
def test_parallel_decode_bounds_work_and_cleans_up_on_close_or_error(fail):
    from threading import current_thread

    threads = set()
    submitted = []

    def decode(index):
        threads.add(current_thread())
        if fail and index == 0:
            raise RuntimeError("decode failed")
        return index

    def source():
        for index in range(100):
            submitted.append(index)
            yield index

    results = gigaam._ordered_decode(decode, source(), 2)
    if fail:
        with pytest.raises(RuntimeError, match="decode failed"):
            next(results)
    else:
        assert next(results) == 0
    results.close()
    assert len(submitted) == 4  # two workers, at most two windows in flight
    assert threads and not any(thread.is_alive() for thread in threads)


def test_cpu_threads_are_restored_after_failure(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(gigaam, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    with pytest.raises(RuntimeError, match="decode failed"), gigaam._cpu_threads("cpu"):
        raise RuntimeError("decode failed")
    assert calls == [1, 8]


@pytest.mark.parametrize("device,apple", [("cuda", True), ("cpu", False)])
def test_thread_tuning_leaves_other_backends_alone(monkeypatch, device, apple):
    import torch

    calls = []
    monkeypatch.setattr(gigaam, "is_apple_silicon", lambda: apple)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    with gigaam._cpu_threads(device):
        pass
    assert calls == []


@pytest.mark.parametrize("decoder", ["rnnt", "ctc"])
def test_v4_uses_e2e_head_and_offsets_words_for_speaker_attribution(monkeypatch, tmp_path, decoder):
    calls = []
    words = [
        SimpleNamespace(start=0.2, end=1.0, text="Привет,"),
        SimpleNamespace(start=1.2, end=2.0, text="мир!"),
    ]

    import numpy as np
    import torch

    e2e_head = object()
    raw_head = object()
    decoding = object()

    def forward(waveform, lengths, language):
        assert torch.is_inference_mode_enabled()
        assert waveform.shape == (1, 48000)
        assert waveform.dtype == torch.float32
        assert lengths.tolist() == [48000]
        assert language == "ru"
        return "encoded", "encoded_lengths"

    def decode_head(head, selected_decoding, encoded, encoded_lengths, lengths, **kwargs):
        assert torch.is_inference_mode_enabled()
        assert head is e2e_head
        assert selected_decoding is decoding
        assert (encoded, encoded_lengths) == ("encoded", "encoded_lengths")
        calls.append(kwargs)
        return [("Привет, мир!", words)]

    def load_model(name, **kwargs):
        assert name == f"v4_{decoder}"
        assert kwargs["device"] == "cpu"
        return SimpleNamespace(
            forward=forward,
            heads={"e2e": e2e_head, "raw": raw_head},
            decodings={"e2e": decoding},
            _decode_head=decode_head,
        )

    monkeypatch.setitem(sys.modules, "gigaam", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(gigaam, "module_available", lambda _: True)
    monkeypatch.setattr(gigaam, "cached_model", lambda key, build: build())
    monkeypatch.setattr(gigaam_v4, "download_model", lambda *a: None)
    monkeypatch.setattr(gigaam, "ensure_repo_downloaded", lambda *a: None)
    monkeypatch.setattr(gigaam, "read_wav_samples", lambda _: np.zeros(208000, dtype=np.float32))
    monkeypatch.setattr(gigaam, "speech_pieces", lambda _: [(160000, 208000)])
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
    assert calls == [{"word_timestamps": True}]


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


def test_memory_audio_matches_legacy_wav_rounding(monkeypatch, tmp_path):
    import wave

    import numpy as np

    from speaker_transcribe.audio import read_wav_samples, slice_wav

    source = tmp_path / "source.wav"
    pcm = np.arange(100000, dtype=np.int16)
    with wave.open(str(source), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm.tobytes())
    lo, hi = 32288, 88288  # lo / rate * rate rounds down by one frame
    piece = slice_wav(source, tmp_path / "legacy.wav", lo / 16000, hi / 16000)
    expected = read_wav_samples(piece)
    seen = []

    def decode(model, samples, device, language):
        np.testing.assert_array_equal(samples, expected)
        seen.append(True)
        return "", []

    monkeypatch.setitem(sys.modules, "gigaam", SimpleNamespace())
    monkeypatch.setattr(gigaam, "module_available", lambda _: True)
    monkeypatch.setattr(gigaam, "cached_model", lambda *a: object())
    monkeypatch.setattr(gigaam_v4, "download_model", lambda *a: None)
    monkeypatch.setattr(gigaam, "ensure_repo_downloaded", lambda *a: None)
    monkeypatch.setattr(gigaam, "speech_pieces", lambda _: [(lo, hi)])
    monkeypatch.setattr(gigaam, "_decode_e2e", decode)
    monkeypatch.setattr(gigaam, "is_apple_silicon", lambda: False)
    settings = Settings(engine="gigaam", whisper_model="gigaam-v4-rnnt")
    assert list(gigaam.transcribe(source, settings, [], {}, None)) == []
    assert seen == [True]

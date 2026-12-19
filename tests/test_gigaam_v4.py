"""v4 and Multilingual-v2 use the official API, E2E head and absolute word timestamps."""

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


@pytest.mark.parametrize(
    "requested,expected",
    [("kk", "kk"), (None, None), ("ja", None)],  # ja: not in the checkpoint, so auto
)
def test_multilingual_v2_reuses_optimized_v4_path(monkeypatch, tmp_path, requested, expected):
    """Same loader, cache, E2E-only decode and parallel workers; language tag passed on."""
    import numpy as np

    loaded, languages, keys = [], [], []

    def load_model(name, **kwargs):
        loaded.append((name, kwargs["device"], kwargs["download_root"]))
        return object()

    def decode(model, samples, device, language):
        languages.append(language)
        return "Сәлем, әлем!", [SimpleNamespace(start=0.1, end=0.5, text="Сәлем,")]

    def cached(key, build):
        keys.append(key)
        return build()

    monkeypatch.setenv("GIGAAM_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "gigaam", SimpleNamespace(load_model=load_model))
    monkeypatch.setattr(gigaam, "module_available", lambda _: True)
    monkeypatch.setattr(gigaam, "cached_model", cached)
    downloads = []
    monkeypatch.setattr(gigaam_v4, "download_model", lambda model, _: downloads.append(model))
    monkeypatch.setattr(gigaam, "ensure_repo_downloaded", lambda *a: None)
    monkeypatch.setattr(gigaam, "read_wav_samples", lambda _: np.zeros(64000, dtype=np.float32))
    monkeypatch.setattr(gigaam, "speech_pieces", lambda _: [(0, 16000), (32000, 48000)])
    monkeypatch.setattr(gigaam, "_decode_e2e", decode)
    monkeypatch.setattr(gigaam, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(gigaam, "perf_cores", lambda: 8)
    messages = []
    settings = Settings(
        engine="gigaam", whisper_model="gigaam-multilingual-v2-rnnt", language=requested
    )
    rows = list(gigaam.transcribe(tmp_path / "t.wav", settings, [], {}, messages.append))

    model = "gigaam-multilingual-v2-rnnt"
    assert downloads == [model]
    assert loaded == [("multilingual_v2_rnnt", "cpu", str(tmp_path))]
    assert keys == [("gigaam", "multilingual_v2_rnnt", "cpu")]
    assert languages == [expected, expected]
    # Pieces come back in order with their absolute start times.
    assert [(r.start, r.text) for r in rows] == [(0.0, "Сәлем, әлем!"), (2.0, "Сәлем, әлем!")]
    assert any("GigaAM Multilingual-v2 (cpu, 2 worker(s))" in m for m in messages)
    assert any("detecting it instead" in m for m in messages) == (requested == "ja")


def test_multilingual_v2_download_and_cache_use_official_files(monkeypatch, tmp_path):
    monkeypatch.setenv("GIGAAM_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(gigaam_v4, "_file_size", lambda _: 10)
    monkeypatch.setattr(model_downloads, "repo_files_cached", lambda *a: True)
    model = "gigaam-multilingual-v2-rnnt"
    assert model_downloads.model_repos("gigaam", model) == [
        (model_downloads.VAD_REPO, model_downloads.VAD_FILES)
    ]
    assert not model_downloads.model_is_cached("gigaam", model)
    assert model_downloads.download_size("gigaam", model) == 30
    for name in gigaam_v4.MODEL_FILES[model]:
        (tmp_path / name).write_bytes(b"x")
    assert model_downloads.model_is_cached("gigaam", model)
    assert model_downloads.download_size("gigaam", model) == 0
    # v4 files do not count as Multilingual-v2 and vice versa.
    assert not gigaam_v4.model_is_cached("gigaam-v4-rnnt")


def test_mps_batches_sort_lengths_within_windows_and_keep_order(monkeypatch):
    monkeypatch.setattr(gigaam, "WINDOW_BATCHES", 2)
    spans = [(0, 50), (0, 10), (0, 40), (0, 20), (0, 30), (0, 5)]
    batches = []

    def decode_batch(batch):
        batches.append([hi for _, hi in batch])
        return [hi for _, hi in batch]

    results = gigaam._windowed_batches(decode_batch, iter(spans), batch_size=2)
    assert list(results) == [50, 10, 40, 20, 30, 5]
    # Shortest first inside each window of four; no batch crosses a window.
    assert batches == [[10, 20], [40, 50], [5, 30]]


@pytest.mark.parametrize("head_device", ["cpu", "meta"])
def test_gpu_batch_decodes_on_the_heads_device(head_device):
    """MPS keeps heads on the CPU, CUDA on the GPU: encoder output follows the head."""
    import numpy as np
    import torch

    calls = {}

    class Moved:
        def __init__(self, name):
            self.name = name

        def float(self):
            return self

        def to(self, device):
            calls.setdefault("moved_to", []).append(str(device))
            return self.name

    def forward(waveform, lengths, language):
        calls["forward"] = (waveform.shape, lengths.tolist(), language)
        assert waveform[1, 2:].abs().sum() == 0  # padded with zeros
        return Moved("encoded"), Moved("encoded_lengths")

    head = torch.nn.Linear(1, 1, device=head_device)

    def decode_head(selected, decoding, encoded, encoded_lengths, lengths, **kwargs):
        assert (selected, decoding, encoded, encoded_lengths) == (
            head,
            "dec",
            "encoded",
            "encoded_lengths",
        )
        calls["decode"] = (lengths.tolist(), kwargs)
        return [("a", []), ("b", [])]

    model = SimpleNamespace(
        _device=torch.device("cpu"),
        forward=forward,
        heads={"e2e": head},
        decodings={"e2e": "dec"},
        _decode_head=decode_head,
    )
    pieces = [np.ones(3, dtype=np.float32), np.ones(2, dtype=np.float32)]
    assert gigaam._decode_e2e_batch(model, pieces, "kk") == [("a", []), ("b", [])]
    assert calls["forward"] == ((2, 3), [3, 2], "kk")
    assert calls["decode"] == ([3, 2], {"word_timestamps": True})
    assert calls["moved_to"] == [head_device, head_device]


@pytest.mark.parametrize(
    "device,requested,expected",
    [("mps", 0, 8), ("cuda", 0, 1), ("cuda", 16, 16), ("mps", 4, 4), ("cpu", 16, 1)],
)
def test_gpu_batch_size_defaults(device, requested, expected):
    assert gigaam.gpu_batch_size(device, requested) == expected


def test_mps_load_keeps_heads_on_cpu(monkeypatch, tmp_path):
    moved = []
    model = SimpleNamespace(heads=SimpleNamespace(to=moved.append))
    sdk = SimpleNamespace(load_model=lambda name, **kwargs: model)
    monkeypatch.setenv("GIGAAM_CACHE_DIR", str(tmp_path))
    assert gigaam._load_pytorch(sdk, "multilingual_v2_rnnt", "mps") is model
    assert moved == ["cpu"]
    gigaam._load_pytorch(sdk, "multilingual_v2_rnnt", "cpu")
    assert moved == ["cpu"]


@pytest.mark.parametrize(
    "overrides,mps,expected",
    [
        ({"gigaam_device": "mps"}, True, "mps"),
        ({"gigaam_device": "mps"}, False, "cpu"),  # no Apple GPU: stay on the CPU
        ({"gigaam_device": "auto"}, True, "cpu"),  # GPU diarization keeps the GPU
        ({"gigaam_device": "auto", "diarize": False}, True, "mps"),
        ({"gigaam_device": "auto", "diarization_device": "cpu"}, True, "mps"),
        ({"gigaam_device": "auto", "diarize": False}, False, "cpu"),
        ({"gigaam_device": "cpu", "diarize": False}, True, "cpu"),
        ({"gigaam_device": "mps", "device": "cuda"}, True, "cuda"),
        ({"gigaam_device": "mps", "whisper_model": "gigaam-v3-e2e-rnnt"}, True, "cpu"),
        ({"gigaam_device": "mps", "engine": "whisper"}, True, "cpu"),
    ],
)
def test_gigaam_device_and_parallel_diarization(monkeypatch, overrides, mps, expected):
    from speaker_transcribe import pipeline, runtime

    monkeypatch.setattr(runtime, "mps_available", lambda: mps)
    values = {
        "engine": "gigaam",
        "whisper_model": "gigaam-multilingual-v2-rnnt",
        "device": "cpu",
        "compute_type": "int8",
        "diarization_device": "mps",
        **overrides,
    }
    settings = Settings(**values)
    if settings.engine == "gigaam":
        assert runtime.gigaam_device(settings) == expected
    # Auto parallel diarization pairs a GPU diarizer only with CPU-bound ASR.
    if settings.engine == "gigaam" and settings.device == "cpu" and settings.diarize:
        assert pipeline.parallel_diarization_enabled(settings) is (expected == "cpu")


def test_invalid_gigaam_device_is_rejected():
    with pytest.raises(ValueError, match="gigaam_device"):
        Settings(gigaam_device="gpu", device="cpu", compute_type="int8")

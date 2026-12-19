"""Reuse prepared samples for pyannote crops, including device fallback."""

from types import SimpleNamespace

import numpy as np
import pytest

from speaker_transcribe import diarization
from speaker_transcribe.config import Settings


@pytest.mark.parametrize("fail_mps", [False, True])
def test_pipeline_uses_one_waveform_and_preserves_speaker_output(monkeypatch, tmp_path, fail_mps):
    calls = []
    devices = []
    samples = np.array([-1.0, 0.0, 0.5], dtype=np.float32)

    class Pipeline:
        @staticmethod
        def from_pretrained(path):
            return Pipeline()

        def to(self, device):
            devices.append(device.type)

        def __call__(self, audio, **kwargs):
            calls.append(audio)
            assert kwargs["min_speakers"] == 2
            assert kwargs["max_speakers"] == 5
            assert audio["waveform"].shape == (1, 3)
            assert audio["sample_rate"] == 16000
            np.testing.assert_array_equal(audio["waveform"].numpy()[0], samples)
            if fail_mps and len(calls) == 1:
                raise RuntimeError("MPS unavailable")
            return SimpleNamespace(
                speaker_diarization=[(SimpleNamespace(start=1.0, end=2.0), "S0")]
            )

    monkeypatch.setattr("pyannote.audio.Pipeline", Pipeline)
    monkeypatch.setattr(diarization, "local_repo_snapshot", lambda _: tmp_path)
    reads = []

    def read(path):
        reads.append(path)
        return samples

    monkeypatch.setattr(diarization, "read_wav_samples", read)
    path = tmp_path / "input.wav"
    segments, mapping = diarization.diarize(path, Settings(diarization_device="mps"), None)
    assert reads == [path]
    assert segments == [{"start": 1.0, "end": 2.0, "speaker": "S0"}]
    assert mapping == {"S0": "Speaker 1"}
    assert devices == (["mps", "cpu"] if fail_mps else ["mps"])
    if fail_mps:
        assert calls[0] is calls[1]


def test_pipeline_is_loaded_once_for_many_files(monkeypatch, tmp_path):
    loads = []

    class Pipeline:
        @staticmethod
        def from_pretrained(path):
            loads.append(path)
            return Pipeline()

        def to(self, device):
            pass

        def __call__(self, audio, **kwargs):
            return SimpleNamespace(speaker_diarization=[])

    monkeypatch.setattr("pyannote.audio.Pipeline", Pipeline)
    monkeypatch.setattr(diarization, "local_repo_snapshot", lambda _: tmp_path)
    monkeypatch.setattr(diarization, "read_wav_samples", lambda _: np.zeros(3, np.float32))
    settings = Settings(diarization_device="cpu")
    for name in ("a.wav", "b.wav", "c.wav"):
        diarization.diarize(tmp_path / name, settings, None)
    assert loads == [tmp_path]


def _fake_diarization_pipeline(batch_size):
    import torch
    from pyannote.audio import Audio
    from pyannote.audio.models.embedding import WeSpeakerResNet34

    torch.manual_seed(0)
    model = WeSpeakerResNet34().eval()

    class Embedding:
        device = torch.device("cpu")
        sample_rate = 16000
        min_num_samples = 400
        model_ = model

        def __call__(self, waveforms, masks=None):
            with torch.inference_mode():
                return self.model_(waveforms, weights=masks).numpy()

    return SimpleNamespace(
        training=False,
        embedding_batch_size=batch_size,
        _embedding=Embedding(),
        _audio=Audio(sample_rate=16000, mono="downmix"),
    )


@pytest.mark.parametrize("exclude_overlap", [False, True])
def test_shared_trunk_embeddings_match_pyannote(exclude_overlap):
    import torch
    from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
    from pyannote.core import SlidingWindow, SlidingWindowFeature

    rng = np.random.default_rng(0)
    num_chunks, num_frames, num_speakers = 7, 50, 3
    masks = (rng.random((num_chunks, num_frames, num_speakers)) > 0.5).astype(np.float32)
    masks[2, :, 1] = 0.0  # inactive speaker
    masks[3, 10:20, 0] = np.nan  # partial stitching
    segs = SlidingWindowFeature(masks, SlidingWindow(start=0.0, duration=2.0, step=0.5))
    noise = rng.standard_normal((1, 16000 * 6)).astype(np.float32) * 0.1
    file = {"waveform": torch.from_numpy(noise), "sample_rate": 16000}

    fake = _fake_diarization_pipeline(batch_size=4)
    expected = SpeakerDiarization.get_embeddings(fake, file, segs, exclude_overlap=exclude_overlap)

    hook_calls = []
    shared = diarization._shared_trunk_get_embeddings(fake, None)
    actual = shared(
        file,
        segs,
        exclude_overlap=exclude_overlap,
        hook=lambda *a, **k: hook_calls.append((k["completed"], k["total"])),
    )

    assert actual.shape == expected.shape == (num_chunks, num_speakers, 256)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4, equal_nan=True)
    # 4 // 3 = 1 chunk per batch → 7 batches, reported 0..7.
    assert hook_calls == [(i, 7) for i in range(8)]


def test_shared_trunk_falls_back_for_other_embedding_models():
    fake = SimpleNamespace(training=False, _embedding=SimpleNamespace(model_=object()))
    calls = []

    def original(file, segs, exclude_overlap=False, hook=None):
        calls.append((file, segs, exclude_overlap))
        return "orig"

    shared = diarization._shared_trunk_get_embeddings(fake, original)
    assert shared("f", "s", exclude_overlap=True) == "orig"
    assert calls == [("f", "s", True)]

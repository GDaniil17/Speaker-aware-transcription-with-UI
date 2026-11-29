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

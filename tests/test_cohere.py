"""Cohere decodes short windows cut at pauses, and the loop guard trims repeats."""

import sys
import wave

import numpy as np

from speaker_transcribe.chunking import FRAME_SECONDS, frame_energy, quiet_spans
from speaker_transcribe.engines.cohere import collapse_repeats, collapse_text


def timed(*texts):
    return [(float(i), float(i + 1), text) for i, text in enumerate(texts)]


def loud(seconds):
    return np.ones(round(seconds / FRAME_SECONDS))


def test_windows_end_at_the_pause_and_cover_the_audio():
    energy = loud(100.0)
    for pause in (23.0, 47.0, 73.0):
        energy[round(pause / FRAME_SECONDS) : round((pause + 0.4) / FRAME_SECONDS)] = 0.0
    spans = quiet_spans(energy, 100.0)
    cuts = [end for _, end in spans[:-1]]
    assert all(
        abs(cut - pause - 0.2) < 0.2 for cut, pause in zip(cuts, (23.0, 47.0, 73.0), strict=True)
    )
    assert spans[0][0] == 0.0 and spans[-1][1] == 100.0
    assert all(left[1] == right[0] for left, right in zip(spans[:-1], spans[1:], strict=True))


def test_windows_stay_between_twenty_and_twenty_eight_seconds_without_pauses():
    spans = quiet_spans(loud(1447.1), 1447.1)
    lengths = [end - start for start, end in spans]
    assert all(20.0 - 1e-6 <= length <= 28.0 + 1e-6 for length in lengths[:-1])
    assert lengths[-1] <= 28.0 and spans[-1][1] == 1447.1


def test_short_audio_is_one_window_and_the_tail_is_never_a_sliver():
    assert quiet_spans(loud(12.0), 12.0) == [(0.0, 12.0)]
    energy = loud(29.0)
    energy[-10:] = 0.0  # the quietest point sits in the last 0.2 s
    spans = quiet_spans(energy, 29.0)
    assert spans[-1][1] - spans[-1][0] >= 2.0


def test_frame_energy_reads_the_wav(tmp_path):
    path = tmp_path / "tone.wav"
    samples = np.zeros(16000, dtype=np.int16)
    samples[8000:] = 16384
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.tobytes())
    energy = frame_energy(path)
    assert len(energy) == 50
    assert energy[:25].max() == 0.0 and np.allclose(energy[25:], 0.25)


def test_a_looping_phrase_keeps_three_copies_and_the_text_after_it():
    words = timed("えっ?", *["おや", "。"] * 10, "何", "だ")
    kept = collapse_repeats(words)
    assert "".join(w[2] for w in kept) == "えっ?おや。おや。おや。何だ"
    assert kept[-1] == words[-1]


def test_repeats_compare_without_punctuation():
    kept = collapse_repeats(timed("さ", "さ。", "さ", "さ、", "さ", "終"))
    assert [w[2] for w in kept] == ["さ", "さ。", "さ", "終"]


def test_short_repeats_and_ordinary_speech_are_left_alone():
    words = timed("は", "は", "は", "大", "丈", "夫", "大", "丈", "夫")
    assert collapse_repeats(words) == words
    assert collapse_repeats([]) == []


def test_text_without_timestamps_is_trimmed_the_same_way():
    assert collapse_text("ボーカル" * 20 + "終わり") == "ボーカル" * 3 + "終わり"
    assert collapse_text("ははは、そうだね") == "ははは、そうだね"


def write_wav(path, samples):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return path


def test_window_cut_matches_the_sliced_wav(tmp_path):
    from speaker_transcribe.audio import read_wav_samples, slice_wav
    from speaker_transcribe.engines.cohere import window_samples

    path = write_wav(tmp_path / "ramp.wav", np.arange(16000 * 3) % 30000)
    samples = read_wav_samples(path)
    for start, end in [(0.0, 3.0), (0.123456, 1.987654), (2.5, 9.0)]:
        cut = slice_wav(path, tmp_path / "cut.wav", start, end)
        assert np.array_equal(window_samples(samples, start, end), read_wav_samples(cut))


def test_only_nano_on_apple_gpu_batches_windows():
    from speaker_transcribe.engines.cohere import window_batch

    nano, full = "cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"
    assert window_batch("mps", nano) > 1
    assert window_batch("mps", full) == 1
    assert (
        window_batch("cpu", nano) == window_batch("cuda", nano) == window_batch("cuda:1", nano) == 1
    )


class _Inputs(dict):
    def to(self, *args, **kwargs):
        return self


class _FakeProcessor:
    """Answers each clip with its own length, so a misordered batch shows up."""

    def __init__(self):
        self.calls = []

    def apply_transcription_request(self, audio, **kwargs):
        clips = audio if isinstance(audio, list) else [audio]
        self.calls.append(len(clips))
        return _Inputs(lengths=[len(c) for c in clips], attention_mask=None, audio_chunk_index=None)

    def decode(self, sequences, **kwargs):
        return [f"n{n}" for n in sequences]

    def align_word_timestamps(self, texts, logits, mask, **kwargs):
        return [{"text": t, "chunks": [{"text": t, "timestamp": (0.5, 1.5)}]} for t in texts]


class _FakeModel:
    device = "cpu"
    dtype = None

    def generate(self, lengths, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(sequences=lengths, alignment_logits=None)


def test_batched_windows_give_the_same_segments_in_order(tmp_path, monkeypatch):
    from speaker_transcribe.config import Settings
    from speaker_transcribe.engines import cohere

    audio = np.full(16000 * 70, 8000)
    for pause in (23.0, 47.0):
        audio[int(pause * 16000) : int((pause + 0.4) * 16000)] = 0
    path = write_wav(tmp_path / "talk.wav", audio)
    spans = quiet_spans(frame_energy(path), 70.0)
    assert len(spans) == 3

    from types import SimpleNamespace

    import torch

    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)  # no MPS on CI runners
    # CI installs no Transformers; the fakes below stand in for what it would load.
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForSpeechSeq2Seq=None, AutoProcessor=None),
    )
    monkeypatch.setattr(cohere, "engine_available", lambda name: True)
    monkeypatch.setattr(cohere, "model_repos", lambda *a: [("repo", [])])

    def run(device):
        processor = _FakeProcessor()
        monkeypatch.setattr(cohere, "cached_model", lambda key, load: (processor, _FakeModel()))
        settings = Settings(
            device=device, language="ja", whisper_model="cohere-transcribe-2.0-nano"
        )
        segments = list(cohere.transcribe(path, settings, [], {}, None))
        return processor.calls, [(s.start, s.end, s.text) for s in segments]

    gpu_calls, gpu_segments = run("mps")
    cpu_calls, cpu_segments = run("cpu")
    assert gpu_calls == [3] and cpu_calls == [1, 1, 1]
    assert gpu_segments == cpu_segments
    expected = [
        (start + 0.5, start + 1.5, f"n{int(end * 16000) - int(start * 16000)}")
        for start, end in spans
    ]
    assert gpu_segments == expected

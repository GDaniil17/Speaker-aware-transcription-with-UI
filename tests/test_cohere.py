"""Cohere decodes short windows cut at pauses, and the loop guard trims repeats."""

import wave

import numpy as np

from speaker_transcribe.engines.cohere import (
    FRAME_SECONDS,
    collapse_repeats,
    collapse_text,
    frame_energy,
    quiet_spans,
)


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

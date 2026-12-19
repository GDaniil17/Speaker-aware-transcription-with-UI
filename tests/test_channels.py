"""Two-channel calls: detection, bleed gating and echo filtering."""

import numpy as np

from speaker_transcribe import channels

RATE = channels.SAMPLE_RATE


def _speech(seconds, seed):
    return np.random.default_rng(seed).normal(0, 0.1, int(seconds * RATE)).astype(np.float32)


def test_detection_separates_calls_from_duplicated_or_silent_channels():
    a, b = _speech(2, 1), _speech(2, 2)
    assert channels.looks_like_separate_speakers(a, b)[0]
    assert not channels.looks_like_separate_speakers(a, a * 0.8)[0]  # same audio, panned
    assert not channels.looks_like_separate_speakers(a, np.zeros_like(a))[0]


def test_gate_silences_bleed_and_keeps_own_speech():
    one, silence = _speech(1, 1), np.zeros(RATE, np.float32)
    own = np.concatenate([one, 0.05 * _speech(1, 2)])  # speaks, then hears the other side
    other = np.concatenate([silence, _speech(1, 2)])
    gated = channels.gate_bleed(own, other)
    hold = int(channels.GATE_HOLD_S * RATE)
    np.testing.assert_array_equal(gated[: RATE - hold], own[: RATE - hold])
    assert not gated[RATE + hold :].any()
    assert len(gated) == len(own)


def test_echo_segments_are_detected():
    own, other = 0.05 * _speech(1, 1), _speech(1, 1)
    assert channels.mostly_bleed(own, other, 0.0, 1.0)
    assert not channels.mostly_bleed(other, own, 0.0, 1.0)

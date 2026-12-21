"""Diarizing while transcribing: deferred attribution must equal attributing at once."""

import threading
import wave
from contextlib import contextmanager

import pytest

from speaker_transcribe import pipeline
from speaker_transcribe.config import Settings
from speaker_transcribe.transcript import (
    PENDING_SPEAKER,
    DeferredDiarization,
    PendingSegment,
    emit_segment,
    speaker_for,
    split_by_speaker,
)
from speaker_transcribe.worker import _row

DIAR = [
    {"start": 0.0, "end": 3.1, "speaker": "S0"},
    {"start": 3.0, "end": 6.5, "speaker": "S1"},
    {"start": 6.4, "end": 12.0, "speaker": "S0"},
]
SP_MAP = {"S0": "Speaker 1", "S1": "Speaker 2"}


def _engine(diar, sp_map):
    """Rows the way the engines produce them, with every attribution helper."""
    words = [(0.2, 0.9, "привет"), (3.2, 3.9, "да"), (4.0, 5.0, "конечно"), (7.0, 8.0, "итак")]
    segments = [
        *split_by_speaker(0.2, 8.0, " привет да конечно итак ", words, diar, sp_map),
        *split_by_speaker(8.5, 9.0, "  без слов ", [], diar, sp_map),
        *split_by_speaker(9.5, 9.9, "один", [(9.5, 9.9, "один")], diar, sp_map),
        emit_segment(10.0, 11.0, " фраза ", diar, sp_map),
        emit_segment(11.0, 11.5, "   ", diar, sp_map),
    ]
    segments = [seg for seg in segments if seg is not None]
    # faster-whisper / MLX attribute a whole segment by its times.
    segments.append(type(segments[0])(11.2, 11.9, speaker_for(11.2, 11.9, diar, sp_map), "ок"))
    return [_row(seg) for seg in segments]


@pytest.mark.parametrize("offset", [0.0, 300.0])
@pytest.mark.parametrize("diar", [DIAR, []])
def test_deferred_rows_attribute_exactly_like_direct_rows(offset, diar):
    shifted = [
        {"start": t["start"] + offset, "end": t["end"] + offset, "speaker": t["speaker"]}
        for t in diar
    ]
    direct = pipeline._unit_segments(
        _engine(pipeline._shift_diar(shifted, offset), SP_MAP), offset, shifted, SP_MAP
    )
    deferred_rows = _engine(DeferredDiarization(), {})
    assert {row[2] for row in deferred_rows} == {PENDING_SPEAKER}
    deferred = pipeline._unit_segments(deferred_rows, offset, shifted, SP_MAP)
    assert deferred == direct
    assert PENDING_SPEAKER not in {seg.speaker for seg in deferred}
    if diar:
        assert {seg.speaker for seg in direct} == {"Speaker 1", "Speaker 2"}


def test_deferred_split_keeps_unstripped_text_and_words():
    (seg,) = split_by_speaker(1.0, 2.0, " a b ", [(1.0, 2.0, "a")], DeferredDiarization(), {})
    assert isinstance(seg, PendingSegment)
    assert (seg.text, seg.words) == (" a b ", [(1.0, 2.0, "a")])
    assert _row(seg) == (1.0, 2.0, PENDING_SPEAKER, " a b ", [(1.0, 2.0, "a")])


def test_shift_keeps_the_deferred_marker():
    marker = DeferredDiarization()
    assert pipeline._shift_diar(marker, 30.0) is marker


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"engine": "gigaam", "diarization_device": "mps"}, True),
        ({"engine": "gigaam", "diarization_device": "cpu"}, False),
        ({"engine": "gigaam", "diarization_device": "cpu", "parallel_diarization": "on"}, True),
        ({"engine": "gigaam", "diarization_device": "mps", "parallel_diarization": "off"}, False),
        ({"engine": "gigaam", "diarization_device": "mps", "stall_timeout": 0}, False),
        ({"engine": "gigaam", "diarization_device": "mps", "diarize": False}, False),
        ({"engine": "whisper", "backend": "mlx", "diarization_device": "mps"}, False),
        ({"engine": "whisper", "backend": "faster-whisper", "diarization_device": "mps"}, True),
        ({"engine": "gigaam", "device": "cuda", "diarization_device": "cuda"}, False),
    ],
)
def test_parallel_diarization_modes(overrides, expected):
    settings = Settings(**{"device": "cpu", "compute_type": "int8", **overrides})
    assert pipeline.parallel_diarization_enabled(settings) is expected


def test_invalid_parallel_mode_is_rejected():
    with pytest.raises(ValueError, match="parallel_diarization"):
        Settings(parallel_diarization="sometimes", device="cpu", compute_type="int8")


def _wav(path, seconds=12):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\0\0" * 16000 * seconds)
    return path


def _patch_runner(monkeypatch, run_job):
    @contextmanager
    def runner(stall_timeout):
        yield run_job

    monkeypatch.setattr(pipeline, "transcription_runner", runner)


def _settings():
    return Settings(engine="gigaam", device="cpu", compute_type="int8", diarization_device="mps")


def test_parallel_run_matches_sequential_run(monkeypatch, tmp_path):
    wav = _wav(tmp_path / "input.wav")
    diarized = threading.Event()
    seen = []

    def diarize(wav_path, settings, progress, on_progress):
        diarized.set()
        on_progress("Diarizing · embeddings", 0.5, None)
        return DIAR, SP_MAP

    def run_job(piece, settings, diar, sp_map, log, on_progress):
        seen.append(isinstance(diar, DeferredDiarization))
        return _engine(diar, sp_map)

    monkeypatch.setattr("speaker_transcribe.diarization.diarize", diarize)
    _patch_runner(monkeypatch, run_job)
    sequential = pipeline._transcribe_all(wav, _settings(), DIAR, SP_MAP, None)
    logs, bars = [], []
    parallel = pipeline._transcribe_while_diarizing(
        wav, _settings(), logs.append, lambda *args: bars.append(args)
    )
    assert diarized.is_set()
    assert seen == [False, True]
    assert parallel == sequential
    # The diarization bar stays quiet while transcription owns the progress bar.
    assert ("Diarizing · embeddings", 0.5, None) not in bars


def test_diarization_error_is_raised_after_transcription(monkeypatch, tmp_path):
    wav = _wav(tmp_path / "input.wav")

    def diarize(*args):
        raise RuntimeError("pyannote failed")

    monkeypatch.setattr("speaker_transcribe.diarization.diarize", diarize)
    _patch_runner(monkeypatch, lambda piece, settings, diar, sp_map, log, bar: [])
    with pytest.raises(RuntimeError, match="pyannote failed"):
        pipeline._transcribe_while_diarizing(wav, _settings(), None, None)


def test_transcription_failure_cancels_diarization(monkeypatch, tmp_path):
    wav = _wav(tmp_path / "input.wav")
    started = threading.Event()
    stopped = []

    def diarize(wav_path, settings, progress, on_progress):
        started.set()
        try:
            while True:  # like pyannote's hook, called after every batch
                on_progress("Diarizing · embeddings", 0.1, None)
                threading.Event().wait(0.01)
        except BaseException as exc:
            stopped.append(type(exc).__name__)
            raise

    def run_job(*args):
        started.wait(5)
        raise ValueError("model missing")

    monkeypatch.setattr("speaker_transcribe.diarization.diarize", diarize)
    _patch_runner(monkeypatch, run_job)
    settings = _settings()
    settings.chunk_fallback = False
    with pytest.raises(ValueError, match="model missing"):
        pipeline._transcribe_while_diarizing(wav, settings, None, None)
    assert stopped == ["_DiarizationCancelled"]


def test_word_timing_offsets_for_split_and_grouped_segments():
    from speaker_transcribe.transcript import emit_segment, timed_groups

    words = [(0.1, 0.5, "Hello"), (0.7, 1.0, "world")]
    diar = [
        {"start": 10.0, "end": 10.6, "speaker": "A"},
        {"start": 10.6, "end": 11.0, "speaker": "B"},
    ]
    speakers = {"A": "Anna", "B": "Dan"}
    pending = DeferredDiarization()
    (split,) = split_by_speaker(0.1, 1.0, "Hello world", words, pending, {})
    rows = pipeline._unit_segments([_row(split)], 10, diar, speakers)
    assert [r.words for r in rows] == [[(10.1, 10.5, "Hello")], [(10.7, 11.0, "world")]]
    ((a, b, text, timings),) = timed_groups(words)
    whole = emit_segment(a, b, text, pending, {}, timings)
    (result,) = pipeline._unit_segments([_row(whole)], 10, diar, speakers)
    assert result.speaker == "Anna"
    assert result.words == [(10.1, 10.5, "Hello"), (10.7, 11.0, "world")]
    result.shift(5)
    assert result.words[0] == (15.1, 15.5, "Hello")

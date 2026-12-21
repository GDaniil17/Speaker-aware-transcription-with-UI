"""CPU scheduling and the batched encoder's fixed audio window."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from speaker_transcribe.config import Settings
from speaker_transcribe.engines import common, whisper


@pytest.mark.parametrize(
    "device,cores,requested,expected",
    [("cpu", 8, 0, 8), ("cpu", 2, 0, 2), ("cpu", 12, 0, 8), ("cpu", 8, 3, 3), ("cuda", 8, 8, 0)],
)
def test_cpu_threads_are_applied_and_part_of_model_cache_key(
    monkeypatch, device, cores, requested, expected
):
    built = []
    calls = []

    def model(name, **kwargs):
        built.append(kwargs)
        return object()

    class Pipeline:
        def __init__(self, model):
            pass

        def transcribe(self, path, **kwargs):
            calls.append(kwargs)
            return iter([SimpleNamespace(start=0, end=1, text=" speech ")]), SimpleNamespace(
                duration=1
            )

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        SimpleNamespace(WhisperModel=model, BatchedInferencePipeline=Pipeline),
    )
    monkeypatch.setattr(whisper, "ensure_whisper_model_downloaded", lambda *a: None)
    monkeypatch.setattr(whisper, "perf_cores", lambda: cores)
    monkeypatch.setattr(common, "_MODEL_CACHE", {})
    settings = Settings(
        device=device,
        compute_type="int8",
        backend="faster-whisper",
        cpu_threads=requested,
        chunk_length=60,
    )

    def run():
        rows = list(whisper.transcribe_faster_whisper(Path("audio.wav"), settings, [], {}, None))
        assert rows[0].text == "speech"

    run()
    run()
    assert len(built) == 1
    assert built[0]["cpu_threads"] == expected
    assert all(call["chunk_length"] == 30 for call in calls)
    if device == "cpu":
        settings.cpu_threads = expected + 1
        settings.chunk_length = 15
        run()
        assert len(built) == 2 and built[-1]["cpu_threads"] == expected + 1
        assert calls[-1]["chunk_length"] == 15


@pytest.mark.parametrize("field", ["cpu_threads", "gigaam_workers"])
def test_negative_cpu_limits_are_rejected(field):
    with pytest.raises(ValueError, match="nonnegative"):
        Settings(**{field: -1})


def test_whisper_output_passes_the_loop_guard(monkeypatch, tmp_path):
    from speaker_transcribe import engines
    from speaker_transcribe.transcript import TranscriptSegment

    looped = [TranscriptSegment(float(i), i + 1.0, "SPEAKER_00", "うん。") for i in range(8)]
    looped.append(TranscriptSegment(8.0, 9.0, "SPEAKER_00", "あ" * 200 + "終わり"))
    monkeypatch.setattr(whisper, "transcribe_mlx", lambda *args: iter(looped))
    settings = Settings(engine="whisper", backend="mlx", diarize=False)

    texts = [s.text for s in engines.transcribe(tmp_path / "a.wav", settings, [], {}, None)]

    assert texts == ["うん。"] * 3 + ["あああ終わり"]


def test_loop_guard_keeps_ordinary_repeats():
    from speaker_transcribe.transcript import TranscriptSegment

    segs = [
        TranscriptSegment(0.0, 1.0, "A", t) for t in ("はい", "はい。", "はい", "いいえ", "はい")
    ]
    assert [s.text for s in common.guard_segments(segs)] == [
        "はい",
        "はい。",
        "はい",
        "いいえ",
        "はい",
    ]


def test_qwen3_asr_is_greedy_on_auto_even_on_cuda():
    assert Settings(engine="qwen3-asr", device="cuda").beam_size == 1
    assert Settings(engine="qwen3-asr", device="cpu", beam_size=4).beam_size == 4
    assert Settings(engine="whisper", device="cuda").beam_size == 5

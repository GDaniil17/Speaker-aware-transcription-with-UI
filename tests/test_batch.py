"""Batch runner: resume, stage timing, throughput summary and output comparison."""

import json
from pathlib import Path

import pytest

from speaker_transcribe import batch


def test_stage_seconds_split_diarization_and_asr():
    events = [
        (0.5, "Loading diarization model"),
        (1.0, "Diarizing on cuda (…)"),
        (4.0, "Diarization done — 2 speaker(s) found."),
        (4.1, "Loading GigaAM model"),
    ]
    assert batch._stage_seconds(events, 10.0) == {"diarization_s": 3.0, "asr_s": 6.0}
    assert batch._stage_seconds([], 7.0) == {"asr_s": 7.0}


def test_summary_projects_daily_hours_from_steady_state():
    records = [
        {"audio_s": 300, "seconds": 60, "first_in_worker": True},  # includes model load
        {"audio_s": 300, "seconds": 10, "first_in_worker": False, "asr_s": 6, "decode_s": 1},
        {"audio_s": 300, "seconds": 10, "first_in_worker": False, "asr_s": 6, "decode_s": 1},
        {"error": "RuntimeError: boom", "seconds": 1, "first_in_worker": False},
    ]
    summary = batch._summarize(records, wall_s=80, workers=2, daily_minutes=45_500)
    assert summary["files_done"] == 3 and summary["files_failed"] == 1
    assert summary["steady_x_real_time"] == pytest.approx(60.0)  # 30x per worker, 2 workers
    assert summary["projected_hours_per_day"] == pytest.approx(45_500 / 60 / 60)
    assert summary["steady_share_asr"] == pytest.approx(0.6)


def test_compare_counts_identical_files_and_word_agreement(tmp_path):
    mine, ref = tmp_path / "mine", tmp_path / "ref"
    for folder, second in ((mine, "привет как дела"), (ref, "привет как твои дела")):
        folder.mkdir()
        (folder / "a.json").write_text(json.dumps([{"text": "один два"}]))
        (folder / "b.json").write_text(json.dumps([{"text": second}]))
    result = batch._compare(mine, ref)
    assert result["files_compared"] == 2 and result["files_identical"] == 1
    assert result["min_word_agreement"] == pytest.approx(0.75)


def test_finished_files_are_skipped(tmp_path, monkeypatch, capsys):
    calls = tmp_path / "calls"
    (calls / "day1").mkdir(parents=True)
    for name in ("a.mp3", "b.wav", "notes.txt"):
        (calls / "day1" / name).write_bytes(b"x")
    out = tmp_path / "out"
    (out / "day1").mkdir(parents=True)
    for fmt in ("json", "txt"):
        (out / "day1" / f"a.{fmt}").write_text("[]")
    monkeypatch.setattr(batch, "_summarize", lambda *a: {"files_failed": 0})
    assert batch.main(["--input-dir", str(calls), "--out-dir", str(out), "--limit", "0"]) == 0
    assert "2 file(s) found, 1 not transcribed yet." in capsys.readouterr().out


def test_limit_takes_the_same_random_sample_every_time(tmp_path, monkeypatch, capsys):
    calls = tmp_path / "calls"
    calls.mkdir()
    for i in range(10):
        (calls / f"{i}.wav").write_bytes(b"x" * (i + 1))
    taken = []

    class FakeQueue:
        def put(self, item):
            if item is not None:
                taken.append(Path(item[0]).name)

    class Context:
        Queue = FakeQueue

        def Process(self, **kwargs):
            raise SystemExit  # stop before starting workers

    monkeypatch.setattr(batch.mp, "get_context", lambda _: Context())
    for _ in range(2):
        with pytest.raises(SystemExit):
            batch.main(
                ["--input-dir", str(calls), "--out-dir", str(tmp_path / "o"), "--limit", "4"]
            )
    first, second = taken[:4], taken[4:]
    assert first == second and len(set(first)) == 4
    assert first == sorted(first, key=lambda n: -int(n.split(".")[0]))  # longest first
    assert first != ["9.wav", "8.wav", "7.wav", "6.wav"]  # not just the largest files

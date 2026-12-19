from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from speaker_transcribe import file_queue, worker
from speaker_transcribe.config import Settings


@pytest.mark.parametrize(
    ("engine", "model", "diarize", "device", "expected"),
    [
        ("gigaam", "gigaam-v4-rnnt", False, "cpu", 4),
        ("gigaam", "gigaam-v4-rnnt", False, "mps", 2),
        ("gigaam", "gigaam-v4-rnnt", True, "cpu", 2),
        ("whisper", "tiny", False, "cpu", 4),
        ("whisper", "large-v3", False, "cpu", 1),
    ],
)
def test_auto_and_explicit_width(monkeypatch, engine, model, diarize, device, expected):
    monkeypatch.setattr(file_queue, "perf_cores", lambda: 8)
    monkeypatch.setattr(file_queue, "max_file_workers", lambda: 12)
    monkeypatch.setattr(file_queue, "asr_runs_on_cpu", lambda _: device == "cpu")
    settings = Settings(engine=engine, whisper_model=model, diarize=diarize, device="cpu")
    assert file_queue.parallelism(settings, 8) == expected
    for limit in [1, 2, 3, 4, 7, 12]:
        assert file_queue.parallelism(settings, 20, limit) == limit
        assert file_queue.parallelism(settings, 1, limit) == 1
    if device == "cpu":
        job = file_queue.budget(settings, 4)
        assert job.cpu_threads == job.gigaam_workers == 2
        assert settings.cpu_threads == settings.gigaam_workers == 0


def test_persistent_leases_exclusive_and_reused():
    pool = worker.WorkerPool(2)
    barrier = Barrier(2)

    def job(timeout):
        with pool.activate(), worker.transcription_runner(timeout) as run:
            barrier.wait(timeout=5)
            assert run.__self__._stall_timeout == timeout
            return id(run.__self__)

    try:
        with ThreadPoolExecutor(2) as executor:
            first = set(executor.map(job, [10, 20]))
            second = set(executor.map(job, [0, 30]))
        assert len(first) == 2 and first == second
        assert worker._active_pool.get() is None
    finally:
        pool.close()


def test_trim_preserves_busy_and_recent_workers(monkeypatch):
    pool = worker.WorkerPool(4)
    closed = []
    for runner in pool._runners:
        monkeypatch.setattr(runner, "close", lambda r=runner: closed.append(r))
    with pool.lease(1) as busy:
        with pool.lease(1) as recent:
            pass
        pool.trim(1)
        assert len(closed) == 2
        assert busy.__self__ not in closed and recent.__self__ not in closed
        with pool.lease(1) as reused:
            assert reused.__self__ is recent.__self__
    pool.close()


def test_more_than_four_workers_are_leased_concurrently():
    pool = worker.WorkerPool(7)
    barrier = Barrier(7)

    def job(_):
        with pool.lease(1) as run:
            barrier.wait(timeout=5)
            return id(run.__self__)

    try:
        with ThreadPoolExecutor(7) as executor:
            assert len(set(executor.map(job, range(7)))) == 7
    finally:
        pool.close()

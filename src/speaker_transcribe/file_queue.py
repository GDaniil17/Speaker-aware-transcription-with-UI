"""Studio file scheduling. Each batch shares the server's warm ASR workers."""

import os
from dataclasses import replace

from speaker_transcribe.config import Settings
from speaker_transcribe.pipeline import asr_runs_on_cpu
from speaker_transcribe.runtime import perf_cores


def max_file_workers() -> int:
    available = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    if hasattr(os, "sched_getaffinity"):
        available = min(available, len(os.sched_getaffinity(0)))
    return max(1, available)


def parallelism(settings: Settings, count: int, requested: int = 0) -> int:
    if not isinstance(requested, int) or requested < 0 or requested > max_file_workers():
        raise ValueError("Invalid file concurrency")
    if requested or count <= 1:
        return min(requested or 1, count)
    if settings.device.startswith("cuda") or settings.engine not in ("whisper", "gigaam"):
        return 1
    if settings.engine == "whisper" and settings.whisper_model not in (
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
    ):
        return 1
    cores = perf_cores()
    if cores < 4:
        return 1
    if settings.diarize or cores < 8:
        return 2
    if settings.engine == "gigaam" and not asr_runs_on_cpu(settings):
        return 2
    if settings.engine == "whisper" and settings.whisper_model not in ("tiny", "tiny.en"):
        return 2
    return min(count, 4)


def budget(settings: Settings, width: int) -> Settings:
    if width <= 1 or not asr_runs_on_cpu(settings):
        return settings
    threads = max(1, min(8, perf_cores()) // width)
    return replace(
        settings,
        cpu_threads=settings.cpu_threads or threads,
        gigaam_workers=settings.gigaam_workers or threads,
    )

"""Measure one file-transcription run and save timings plus output for comparison.

Use the same interpreter, input and arguments for both revisions. Set PYTHONPATH
when benchmarking a different checkout; model downloads should already be cached.
Example: uv run python scripts/benchmark_transcription.py --input recording.mov \
    --out-dir out/performance/after
"""

from __future__ import annotations

import argparse
import json
import platform
import threading
import time
from dataclasses import asdict
from pathlib import Path

from speaker_transcribe.catalog import GIGAAM_MODELS, gigaam_languages
from speaker_transcribe.config import Settings
from speaker_transcribe.export import export
from speaker_transcribe.pipeline import parallel_diarization_enabled, run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--model", choices=list(GIGAAM_MODELS), default="gigaam-v4-rnnt")
    parser.add_argument("--language", default="ru", help="Language code, or 'auto'.")
    parser.add_argument("--no-diarize", action="store_true")
    parser.add_argument("--min-speakers", type=int, default=2)
    parser.add_argument("--max-speakers", type=int, default=5)
    parser.add_argument("--stall-timeout", type=float, default=600.0)
    parser.add_argument("--gigaam-workers", type=int, default=0)
    parser.add_argument("--gigaam-device", choices=["auto", "cpu", "mps"], default="auto")
    parser.add_argument("--parallel-diarization", choices=["auto", "on", "off"], default="auto")
    args = parser.parse_args()
    if args.language != "auto" and args.language not in gigaam_languages(args.model):
        parser.error(f"{args.model} does not support language {args.language}")
    if args.start < 0 or (args.duration is not None and args.duration <= 0):
        parser.error("--start must be nonnegative and --duration must be positive")
    if not 1 <= args.min_speakers <= args.max_speakers:
        parser.error("speaker limits must satisfy 1 <= min <= max")
    if args.gigaam_workers < 0:
        parser.error("--gigaam-workers must be nonnegative")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    settings = Settings(
        input_path=args.input,
        start=args.start,
        duration=args.duration,
        engine="gigaam",
        whisper_model=args.model,
        language=None if args.language == "auto" else args.language,
        diarize=not args.no_diarize,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        stall_timeout=args.stall_timeout,
        skip_failed_chunks=False,
        gigaam_workers=args.gigaam_workers,
        gigaam_device=args.gigaam_device,
        parallel_diarization=args.parallel_diarization,
    )
    events: list[dict] = []
    done = threading.Event()
    peak_rss = [0]
    memory_available = False
    try:
        import psutil

        process = psutil.Process()
        memory_available = True
    except ImportError:
        process = None

    def sample_memory() -> None:
        while not done.wait(0.2):
            if process is None:
                return
            try:
                rss = process.memory_info().rss
                for child in process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        continue
                peak_rss[0] = max(peak_rss[0], rss)
            except psutil.Error:
                continue

    thread = threading.Thread(target=sample_memory, daemon=True)
    thread.start()

    def log(message: str) -> None:
        elapsed = time.perf_counter() - started
        events.append({"at_s": elapsed, "message": message})
        print(f"{elapsed:.3f}s {message}", flush=True)

    last = [None, -1]

    def progress(stage: str, fraction: float, eta: float | None) -> None:
        bucket = int(fraction * 10)
        if stage != last[0] or bucket > last[1]:
            print(f"{stage}: {fraction:.1%}, ETA {eta}", flush=True)
            last[:] = [stage, bucket]

    try:
        rows = run_pipeline(settings, progress=log, on_progress=progress)
    finally:
        done.set()
        thread.join()
    elapsed = time.perf_counter() - started
    stages = [
        {
            "message": event["message"],
            "seconds": (events[i + 1]["at_s"] if i + 1 < len(events) else elapsed) - event["at_s"],
        }
        for i, event in enumerate(events)
    ]
    result = {
        "elapsed_s": elapsed,
        "stages": stages,
        "events": events,
        # Sum of RSS across the process tree, sampled every 200 ms. Shared
        # pages may be counted twice; this is not physical RAM or GPU VRAM.
        "peak_process_tree_rss_mib": peak_rss[0] / 2**20 if memory_available else None,
        "segments": len(rows),
        "speakers": sorted({row.speaker for row in rows}),
        "settings": {
            "engine": settings.engine,
            "model": settings.whisper_model,
            "asr_device": settings.device,
            "diarization_device": settings.diarization_device,
            "diarize": settings.diarize,
            "min_speakers": settings.min_speakers,
            "max_speakers": settings.max_speakers,
            "start": settings.start,
            "duration": settings.duration,
            "stall_timeout": settings.stall_timeout,
            "gigaam_workers": settings.gigaam_workers,
            "gigaam_device": settings.gigaam_device,
            "parallel_diarization": settings.parallel_diarization,
            "parallel_diarization_used": parallel_diarization_enabled(settings),
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    for filename, data in [
        ("metrics.json", result),
        ("segments.json", [asdict(row) for row in rows]),
    ]:
        (args.out_dir / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (args.out_dir / "transcript.txt").write_text(export(rows, "txt"), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()

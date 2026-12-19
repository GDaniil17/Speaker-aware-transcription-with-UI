"""Measure a cold batch and repeated warm batches with a fixed CPU thread budget."""

import argparse
import hashlib
import json
import multiprocessing
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def recognize(job):
    path, mode, threads, diarize = job
    from speaker_transcribe.config import Settings
    from speaker_transcribe.pipeline import run_pipeline

    giga = mode.startswith("gigaam")
    settings = Settings(
        input_path=str(path),
        engine="gigaam" if giga else "whisper",
        whisper_model="gigaam-v4-rnnt" if giga else "tiny",
        device="cpu",
        backend="mlx" if mode == "mlx" else "faster-whisper",
        gigaam_device="mps" if mode == "gigaam-mps" else "cpu",
        cpu_threads=threads,
        gigaam_workers=threads,
        language="ru",
        diarize=diarize,
        stall_timeout=0,
        beam_size=1,
        temperature=0.0,
    )
    rows = run_pipeline(settings)
    if not rows:
        raise RuntimeError(f"No speech detected in {path}")
    return hashlib.sha256(" ".join(r.text for r in rows).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["gigaam-cpu", "gigaam-mps", "faster-whisper", "mlx"],
        choices=["gigaam-cpu", "gigaam-mps", "faster-whisper", "mlx"],
    )
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--diarize", action="store_true")
    args = parser.parse_args()
    if min(*args.workers, args.threads, args.repeats) < 1 or max(args.workers) > len(args.files):
        parser.error("Use positive counts and at least one file per worker.")
    for mode in args.modes:
        for count in args.workers:
            threads = max(1, args.threads // count)
            jobs = [(path, mode, threads, args.diarize) for path in args.files]
            times = []
            outputs = []
            with ProcessPoolExecutor(
                max_workers=count, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                for _ in range(args.repeats + 1):
                    start = time.perf_counter()
                    hashes = list(pool.map(recognize, jobs))
                    times.append(round(time.perf_counter() - start, 3))
                    outputs.append(hashlib.sha256("".join(hashes).encode()).hexdigest()[:16])
            print(
                json.dumps(
                    {
                        "mode": mode,
                        "diarize": args.diarize,
                        "workers": count,
                        "threads": threads,
                        "cold": times[0],
                        "warm": times[1:],
                        "median": statistics.median(times[1:]),
                        "outputs": outputs,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()

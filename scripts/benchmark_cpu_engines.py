"""Compare CPU scheduling through the production engine, with identical output checks.

Pass a prepared mono PCM16 16 kHz WAV and locally cached weights. Model loading
and a short warmup are excluded. GigaAM timings include audio reading and VAD;
Whisper timings include decoding the WAV, VAD, features and segment generation.
Example: .venv/bin/python scripts/benchmark_cpu_engines.py --engine gigaam \
    --wav out/input.wav --output out/cpu-benchmark.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from speaker_transcribe.audio import slice_wav, wav_duration
from speaker_transcribe.config import Settings
from speaker_transcribe.engines import gigaam, whisper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["gigaam", "whisper"], required=True)
    parser.add_argument("--model", help="Model ID, or a local CTranslate2 directory for Whisper")
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--counts", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = args.counts or ([1, 0, 1, 0] if args.engine == "gigaam" else [4, 0, 4, 0])
    if any(count < 0 for count in counts) or (args.seconds is not None and args.seconds <= 0):
        parser.error("Counts must be nonnegative and --seconds must be positive")
    model = args.model or ("gigaam-v4-rnnt" if args.engine == "gigaam" else "large-v3-turbo")
    run = gigaam.transcribe if args.engine == "gigaam" else whisper.transcribe_faster_whisper
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reference = None
    records = []
    with TemporaryDirectory(prefix="cpu_bench_") as tmp:
        source = args.wav
        if args.seconds is not None:
            source = slice_wav(source, Path(tmp) / "clip.wav", 0, args.seconds)
        duration = wav_duration(source)
        warmup = slice_wav(source, Path(tmp) / "warmup.wav", 0, min(4, duration))
        for count in counts:
            settings = Settings(
                engine=args.engine,
                whisper_model=model,
                device="cpu",
                compute_type="int8",
                backend="faster-whisper",
                language="ru",
                temperature=0,
                beam_size=1,
                diarize=False,
                cpu_threads=count if args.engine == "whisper" else 0,
                gigaam_workers=count if args.engine == "gigaam" else 0,
                gigaam_device="cpu",  # this script measures CPU scheduling
            )
            list(run(warmup, settings, [], {}, None))
            events = []
            started = time.perf_counter()
            rows = list(run(source, settings, [], {}, events.append))
            elapsed = time.perf_counter() - started
            segments = [asdict(row) for row in rows]
            if reference is None:
                reference = segments
            record = {
                "engine": args.engine,
                "model": model,
                "count": count,
                "audio_seconds": duration,
                "seconds": elapsed,
                "exact": segments == reference,
                "events": events,
                "segments": segments,
            }
            records.append(record)
            args.output.write_text(
                json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(json.dumps({k: v for k, v in record.items() if k != "segments"}), flush=True)
            if segments != reference:
                raise RuntimeError("Engine output changed; inspect the saved benchmark results")


if __name__ == "__main__":
    main()

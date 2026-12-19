"""Transcribe a folder of recordings with models kept loaded, and measure throughput.

    transcribe-batch --input-dir calls/ --out-dir transcripts/ --workers 2

Each worker process loads the models once and takes the next file from a shared
queue (longest first, so workers finish together). Finished files are skipped on
the next run, so an interrupted day resumes where it stopped. The summary gives
throughput in audio seconds per wall second ("x real time") and the hours a daily
volume would take at that rate, which is how to size GPU capacity.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

MEDIA = {
    ".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma", ".amr",
    ".mp4", ".mkv", ".mov", ".webm", ".avi",
}  # fmt: skip


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="transcribe-batch", description=__doc__.split("\n\n")[0])
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--glob", default="**/*", help="Which files to take (default: all media).")
    p.add_argument("--engine", default="gigaam")
    p.add_argument("--model", default="gigaam-multilingual-v2-rnnt")
    p.add_argument("--language", default="auto", help="Language code or 'auto'.")
    p.add_argument("--no-diarize", action="store_true", help="Skip speaker identification.")
    p.add_argument(
        "--channels",
        choices=["mix", "split", "auto"],
        default="mix",
        help="Two-channel calls: split = one speaker per channel (no diarization), "
        "auto = split when the channels hold different speakers, mix = mono + diarization.",
    )
    p.add_argument("--min-speakers", type=int, default=1)
    p.add_argument("--max-speakers", type=int, default=5)
    p.add_argument("--gigaam-batch", type=int, default=0, help="Pieces per GPU call (0 = auto).")
    p.add_argument("--workers", type=int, default=1, help="Processes sharing the GPU.")
    p.add_argument("--formats", nargs="+", default=["json", "txt"])
    p.add_argument(
        "--limit",
        type=int,
        help="Process at most this many files: a random sample (fixed by --seed), so "
        "benchmark runs with different settings get the same representative files.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="Redo files that already have output.")
    p.add_argument(
        "--daily-minutes", type=float, default=0, help="Daily audio volume to project hours for."
    )
    p.add_argument("--compare-to", type=Path, help="Reference out-dir to compare JSON outputs.")
    p.add_argument("--summary", type=Path, help="Summary JSON path (default: out-dir).")
    return p


def _outputs(out_dir: Path, source: Path, root: Path, formats) -> list[Path]:
    stem = out_dir / source.relative_to(root).with_suffix("")
    return [stem.with_name(f"{stem.name}.{fmt}") for fmt in formats]


def _stage_seconds(events: list[tuple[float, str]], total: float) -> dict:
    """Split one in-process run into diarization and ASR from its progress log.

    In-process runs (stall_timeout=0) diarize first, then transcribe, so the time
    after "Diarization done" is ASR (plus the negligible speaker merge).
    """
    diar_start = next((t for t, m in events if m.startswith("Diarizing on")), None)
    diar_end = next((t for t, m in events if m.startswith("Diarization done")), None)
    if diar_start is None or diar_end is None:
        return {"asr_s": total}
    return {"diarization_s": diar_end - diar_start, "asr_s": total - diar_end}


def _timed_log(events: list):
    return lambda message: events.append((time.perf_counter(), message))


def _worker(config: dict, tasks, results) -> None:
    """Process files until the queue yields None; models load on the first file."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    from speaker_transcribe.audio import prepare_audio, wav_duration
    from speaker_transcribe.config import Settings
    from speaker_transcribe.export import export
    from speaker_transcribe.pipeline import run_pipeline

    first = True
    while (task := tasks.get()) is not None:
        source, targets = Path(task[0]), [Path(t) for t in task[1]]
        record = {"file": str(source), "worker": os.getpid(), "first_in_worker": first}
        first = False
        started = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="batch_") as tmp:
                wav = Path(tmp) / "input.wav"
                prepare_audio(source, wav, keep_channels=True)  # stereo calls stay stereo
                record["audio_s"] = wav_duration(wav)
                record["decode_s"] = time.perf_counter() - started
                settings = Settings(
                    input_path=str(wav),
                    engine=config["engine"],
                    whisper_model=config["model"],
                    language=None if config["language"] == "auto" else config["language"],
                    diarize=config["diarize"],
                    channels=config["channels"],
                    min_speakers=config["min_speakers"],
                    max_speakers=config["max_speakers"],
                    gigaam_batch=config["gigaam_batch"],
                    stall_timeout=0,  # in-process: models stay loaded between files
                )
                events: list[tuple[float, str]] = []
                run_started = time.perf_counter()
                segments = run_pipeline(settings, progress=_timed_log(events))
                pipeline_s = time.perf_counter() - run_started
                shifted = [(t - run_started, m) for t, m in events]
                record.update(_stage_seconds(shifted, pipeline_s))
            for target, fmt in zip(targets, config["formats"], strict=True):
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".partial")
                partial.write_text(export(segments, fmt, settings.diarize), encoding="utf-8")
                partial.replace(target)
            record["segments"] = len(segments)
            record["speakers"] = len({s.speaker for s in segments})
        except Exception as exc:  # keep going: one bad file must not stop the day
            record["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        record["seconds"] = time.perf_counter() - started
        try:
            import torch

            if torch.cuda.is_available():
                record["gpu_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        except Exception:
            pass
        results.put(record)


def _words(path: Path) -> list[str]:
    segments = json.loads(path.read_text(encoding="utf-8"))
    return re.findall(r"\w+", " ".join(s["text"] for s in segments).lower())


def _agreement(a: list[str], b: list[str]) -> float:
    from difflib import SequenceMatcher

    if not a and not b:
        return 1.0
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    return sum(block.size for block in matcher.get_matching_blocks()) / max(len(a), len(b))


def _compare(out_dir: Path, reference: Path) -> dict:
    """Identical JSON files, and word agreement for the rest, against a reference run."""
    identical, compared, agreements = 0, 0, []
    for mine in sorted(out_dir.rglob("*.json")):
        if mine.name == "batch-summary.json":
            continue
        theirs = reference / mine.relative_to(out_dir)
        if not theirs.is_file():
            continue
        compared += 1
        if mine.read_bytes() == theirs.read_bytes():
            identical += 1
            agreements.append(1.0)
        else:
            agreements.append(_agreement(_words(theirs), _words(mine)))
    return {
        "reference": str(reference),
        "files_compared": compared,
        "files_identical": identical,
        "mean_word_agreement": sum(agreements) / len(agreements) if agreements else None,
        "min_word_agreement": min(agreements) if agreements else None,
    }


def _summarize(records: list[dict], wall_s: float, workers: int, daily_minutes: float) -> dict:
    done = [r for r in records if "error" not in r]
    audio = sum(r["audio_s"] for r in done)
    # Steady state: each worker's first file includes loading the models.
    steady = [r for r in done if not r["first_in_worker"]]
    summary = {
        "files_done": len(done),
        "files_failed": len(records) - len(done),
        "audio_hours": audio / 3600,
        "wall_seconds": wall_s,
        "workers": workers,
        "x_real_time": audio / wall_s if wall_s else None,
        "mean_file_audio_s": audio / len(done) if done else None,
        "mean_file_seconds": sum(r["seconds"] for r in done) / len(done) if done else None,
    }
    if steady:
        # Workers run side by side, so throughput adds up across them.
        per_worker = sum(r["audio_s"] for r in steady) / sum(r["seconds"] for r in steady)
        summary["steady_x_real_time"] = per_worker * workers
        for stage in ("decode_s", "diarization_s", "asr_s"):
            values = [r[stage] for r in steady if stage in r]
            if values:
                summary[f"steady_share_{stage[:-2]}"] = sum(values) / sum(
                    r["seconds"] for r in steady if stage in r
                )
    peaks = [r["gpu_peak_mib"] for r in done if "gpu_peak_mib" in r]
    if peaks:
        summary["gpu_peak_mib_per_worker"] = max(peaks)
    rate = summary.get("steady_x_real_time") or summary["x_real_time"]
    if daily_minutes and rate:
        hours = daily_minutes * 60 / rate / 3600
        summary["daily_minutes"] = daily_minutes
        summary["projected_hours_per_day"] = hours
        summary["gpus_for_24h"] = hours / 24
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.workers < 1 or args.gigaam_batch < 0:
        print("Error: --workers must be >= 1 and --gigaam-batch >= 0.", file=sys.stderr)
        return 2
    root = args.input_dir.resolve()
    files = [p for p in root.glob(args.glob) if p.is_file() and p.suffix.lower() in MEDIA]
    out_dir = args.out_dir.resolve()
    todo = []
    for path in sorted(files, key=lambda p: p.stat().st_size, reverse=True):
        targets = _outputs(out_dir, path, root, args.formats)
        if args.overwrite or not all(t.is_file() for t in targets):
            todo.append((str(path), [str(t) for t in targets]))
    print(f"{len(files)} file(s) found, {len(todo)} not transcribed yet.")
    if args.limit is not None and args.limit < len(todo):
        keep = set(random.Random(args.seed).sample(range(len(todo)), max(0, args.limit)))
        todo = [item for i, item in enumerate(todo) if i in keep]  # still longest first
        print(f"Taking a random sample of {len(todo)} (seed {args.seed}).")
    print(f"Processing {len(todo)} file(s) with {args.workers} worker(s).")
    config = {
        "engine": args.engine,
        "model": args.model,
        "language": args.language,
        "diarize": not args.no_diarize,
        "channels": args.channels,
        "min_speakers": args.min_speakers,
        "max_speakers": args.max_speakers,
        "gigaam_batch": args.gigaam_batch,
        "formats": args.formats,
    }
    records: list[dict] = []
    started = time.perf_counter()
    if todo:
        context = mp.get_context("spawn")  # CUDA cannot be shared with forked children
        tasks, results = context.Queue(), context.Queue()
        for item in todo:
            tasks.put(item)
        workers = min(args.workers, len(todo))
        for _ in range(workers):
            tasks.put(None)
        procs = [
            context.Process(target=_worker, args=(config, tasks, results), daemon=True)
            for _ in range(workers)
        ]
        for proc in procs:
            proc.start()
        audio_done = 0.0
        while len(records) < len(todo):
            try:
                record = results.get(timeout=30)
            except Exception:
                if not any(proc.is_alive() for proc in procs):
                    print("Error: all workers exited early.", file=sys.stderr)
                    break
                continue
            records.append(record)
            name = Path(record["file"]).name
            if "error" in record:
                print(f"[{len(records)}/{len(todo)}] FAILED {name}: {record['error']}", flush=True)
                continue
            audio_done += record["audio_s"]
            elapsed = time.perf_counter() - started
            print(
                f"[{len(records)}/{len(todo)}] {name}: {record['audio_s']:.0f} s audio in "
                f"{record['seconds']:.1f} s | overall {audio_done / elapsed:.1f}x real time",
                flush=True,
            )
        for proc in procs:
            proc.join(timeout=10)
    summary = _summarize(records, time.perf_counter() - started, args.workers, args.daily_minutes)
    summary["config"] = config
    if args.compare_to:
        summary["comparison"] = _compare(out_dir, args.compare_to.resolve())
    summary_path = args.summary or out_dir / "batch-summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"summary": summary, "files": records}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 1 if summary["files_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

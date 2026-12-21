"""Measure Studio operations in an isolated library, with optional real transcription."""

import argparse
import os
import statistics
import tempfile
import time
import wave
from pathlib import Path


def measure(label, fn, count=25):
    fn()
    samples = []
    for _ in range(count):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    print(
        f"{label}: median {statistics.median(samples):.2f} ms, "
        f"p95 {sorted(samples)[int(count * 0.95)]:.2f} ms (n={count})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lines", type=int, default=1200)
    parser.add_argument("--audio", type=Path, help="Optional short recording for real ASR")
    parser.add_argument("--language", default="en")
    parser.add_argument("--engine", choices=["whisper", "canary", "voxtral"], default="whisper")
    parser.add_argument("--model", default="large-v3-turbo", help="Whisper model")
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--nemotron", action="store_true")
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()
    if args.lines < 1:
        parser.error("--lines must be positive")

    from speaker_transcribe.catalog import ENGINES, SPEECH_REPOS
    from speaker_transcribe.config import Settings
    from speaker_transcribe.documents import docx, markdown
    from speaker_transcribe.transcript import TranscriptSegment
    from speaker_transcribe.ui.library import Recording
    from speaker_transcribe.ui.player import player_html
    from speaker_transcribe.ui.run import _execute, _LiveStatus
    from speaker_transcribe.ui.source import Source
    from speaker_transcribe.worker import WorkerPool

    with tempfile.TemporaryDirectory() as temp:
        os.environ["SPEAKER_LIBRARY"] = temp
        source = args.audio or Path(temp) / "silence.wav"
        if not args.audio:
            with wave.open(str(source), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                stream.writeframes(bytes(32000))
        rows = [
            TranscriptSegment(
                i * 3, i * 3 + 2, "A", "Пример для проверки скорости редактирования реплик."
            )
            for i in range(args.lines)
        ]
        item = Recording(Source(path=str(source)), segments=rows)
        item.save()
        print(f"{args.lines} lines, timings exclude browser rendering")
        measure("Editor HTML", lambda: player_html(None, False, rows))
        measure("Edit", lambda: item.edit({"changes": {"0": {"text": "Edited"}}}))
        measure("Save full", item.save, 7)
        measure("Checkpoint", item.checkpoint, 7)
        for writer in (docx, markdown):
            measure(writer.__name__, lambda writer=writer: writer(item.edited_segments()))
        if args.audio:
            pool = WorkerPool(1)
            settings = Settings(
                input_path=item.source.path,
                language=args.language,
                backend=args.backend,
                engine=args.engine,
                whisper_model=args.model
                if args.engine == "whisper"
                else next(iter(ENGINES[args.engine].models)),
                dictionary=args.dictionary.read_text(encoding="utf-8-sig")
                if args.dictionary
                else "",
                diarize=args.nemotron,
                **({"diarization_model": SPEECH_REPOS["nemotron"]} if args.nemotron else {}),
            )
            try:
                for i in range(4):
                    start = time.perf_counter()
                    _execute(pool, item, settings, _LiveStatus())
                    elapsed = time.perf_counter() - start
                    if item.error:
                        raise RuntimeError(item.error)
                    print(
                        f"{settings.whisper_model} {settings.device} run {i + 1}: "
                        f"{elapsed:.3f}s for {item.duration:.2f}s ({item.duration / elapsed:.1f}x)"
                    )
            finally:
                pool.close()


if __name__ == "__main__":
    main()

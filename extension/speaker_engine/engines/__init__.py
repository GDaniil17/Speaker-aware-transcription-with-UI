"""ASR engines. `transcribe` dispatches to the one a run's settings select.

Each engine module imports its model library lazily, inside `transcribe`, so an
engine that is not installed costs nothing until it is picked.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from speaker_engine.config import Settings
from speaker_engine.engines.common import ProgressBarFn, ProgressFn, guard_segments
from speaker_engine.transcript import TranscriptSegment


def transcribe(
    wav_path: Path,
    settings: Settings,
    diar: list[dict],
    sp_map: dict,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
) -> Iterator[TranscriptSegment]:
    """Dispatch to the configured transcription engine."""
    if settings.engine == "cohere":
        from speaker_engine.engines import cohere as engine
    else:
        from speaker_engine.engines import whisper

        if settings.backend == "mlx":
            run = whisper.transcribe_mlx
        else:
            run = whisper.transcribe_faster_whisper
        # Whisper can loop on one syllable through music; cut such runs.
        yield from guard_segments(run(wav_path, settings, diar, sp_map, progress, on_progress))
        return
    yield from engine.transcribe(wav_path, settings, diar, sp_map, progress, on_progress)

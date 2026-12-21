"""End to end: prepare audio, diarize, transcribe, attribute speakers."""

from __future__ import annotations

import tempfile
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from speaker_transcribe.audio import prepare_audio, slice_wav, wav_duration
from speaker_transcribe.chunking import Unit, run_with_fallback
from speaker_transcribe.config import Settings
from speaker_transcribe.engines.common import ProgressBarFn, ProgressFn, log
from speaker_transcribe.transcript import (
    PENDING_SPEAKER,
    DeferredDiarization,
    TranscriptSegment,
    attribute_pending,
)
from speaker_transcribe.worker import transcription_runner

__all__ = ["TranscriptSegment", "run_pipeline"]


def _shift_diar(diar: list[dict], offset: float) -> list[dict]:
    """Diarization turns moved into a chunk's own timeline.

    Speaker attribution compares transcript times against diarization times, so
    a chunk that starts at 5:00 needs turns expressed from its own zero.
    """
    if not offset or isinstance(diar, DeferredDiarization):
        return diar
    return [
        {"start": turn["start"] - offset, "end": turn["end"] - offset, "speaker": turn["speaker"]}
        for turn in diar
    ]


def _unit_progress(
    unit: Unit,
    total: float,
    on_progress: ProgressBarFn | None,
) -> ProgressBarFn | None:
    """Map one chunk's progress onto the whole file's progress bar."""
    if on_progress is None or unit.chunk_size is None:
        return on_progress  # one call over everything — its progress is the run's

    def report(stage: str, frac: float, eta: float | None) -> None:
        if not stage.startswith("Transcribing"):
            on_progress(stage, frac, eta)  # downloading a model — its own scale
            return
        # Engines that return everything in one call report no progress inside a
        # chunk; the chunk boundaries themselves still move the bar along.
        inside = 0.0 if "no live progress" in stage else min(max(frac, 0.0), 1.0)
        elapsed = unit.start + inside * unit.duration
        done = min(elapsed / total, 1.0) if total > 0 else 0.0
        on_progress(f"Transcribing · {unit.short_label}", done, None)

    return report


def _unit_segments(rows, offset: float, diar: list[dict], sp_map: dict) -> list[TranscriptSegment]:
    """One unit's rows on the whole file's timeline, attributing any deferred ones.

    Deferred rows are attributed in the unit's own timeline against the same
    shifted turns the engine would have seen, then moved by the same offset, so
    the result is the one an engine attributing them itself would have produced.
    """
    local = _shift_diar(diar, offset)
    segments: list[TranscriptSegment] = []
    for row in rows:
        start, end, speaker, text = row[:4]
        if speaker == PENDING_SPEAKER:
            words = row[4] if len(row) > 4 else None
            attributed = list(attribute_pending(start, end, text, words, local, sp_map))
            if len(row) > 5:
                attributed[0].words = row[5]
        else:
            attributed = [
                TranscriptSegment(start, end, speaker, text, row[4] if len(row) > 4 else None)
            ]
        for seg in attributed:
            seg.shift(offset)
            segments.append(seg)
    return segments


def _detect_speech(wav_path: Path, settings: Settings, progress):
    if settings.silence_filter == "off":
        return None
    from speaker_transcribe.silence import speech_regions

    log(progress, f"Detecting speech · {settings.silence_filter}…")
    return speech_regions(wav_path, settings.silence_filter)


def _transcribe_all(
    wav_path: Path,
    settings: Settings,
    diar: list[dict],
    sp_map: dict,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
    diarization: Callable[[], tuple[list[dict], dict]] | None = None,
    regions: list[tuple[float, float]] | None = None,
) -> list[TranscriptSegment]:
    """Transcribe the prepared WAV, cutting it into chunks whenever it stalls.

    With `diarization`, speakers are not known yet: engines get a
    `DeferredDiarization`, and `diarization()` is waited for only once all audio
    has been transcribed, to attribute the kept segments.
    """
    if diarization is not None:
        diar, sp_map = DeferredDiarization(), {}
    total = wav_duration(wav_path)
    ladder = tuple(settings.chunk_ladder) if settings.chunk_fallback else ()
    chunk_dir = wav_path.parent / "chunks"

    if regions == []:
        return []
    if regions is not None:
        # The input is already cropped. Avoid another faster-whisper VAD pass.
        settings = replace(settings, vad_filter=False)

    with transcription_runner(settings.stall_timeout) as run_job:

        def run_unit(unit: Unit) -> list:
            if regions is None or unit.index == 1 or unit.index % 25 == 0:
                log(progress, f"Transcribing {unit.label}…")
            whole = unit.chunk_size is None and unit.start <= 0 and unit.end >= total - 0.05
            piece = (
                wav_path
                if whole
                else slice_wav(
                    wav_path,
                    chunk_dir / f"chunk_{int(unit.start)}_{int(unit.end)}.wav",
                    unit.start,
                    unit.end,
                )
            )
            try:
                # Avoid thousands of repeated model-loading messages on long files.
                detail = progress if regions is None or unit.index == 1 else None
                rows = run_job(
                    piece,
                    replace(settings, start=0.0, duration=unit.duration),
                    _shift_diar(diar, unit.start),
                    sp_map,
                    detail,
                    _unit_progress(unit, total, on_progress),
                )
            finally:
                if not whole:
                    piece.unlink(missing_ok=True)
            if diarization is not None:
                return [(unit.start, rows)]
            return _unit_segments(rows, unit.start, diar, sp_map)

        segments = run_with_fallback(
            total,
            ladder,
            run_unit,
            log=progress,
            whole_file_first=settings.try_whole_file_first,
            skip_failed=settings.skip_failed_chunks,
            regions=regions,
        )

    if diarization is not None:
        diar, sp_map = diarization()
        segments = [
            seg for offset, rows in segments for seg in _unit_segments(rows, offset, diar, sp_map)
        ]
    segments.sort(key=lambda seg: seg.start)
    if on_progress:
        on_progress("Transcribing", 1.0, 0.0)
    return segments


class _DiarizationCancelled(BaseException):
    """Stops a background diarization whose transcription failed.

    A BaseException, so diarization's own MPS-to-CPU retry does not catch it.
    """


def asr_runs_on_cpu(settings: Settings) -> bool:
    """True when the selected ASR engine and backend compute on the CPU."""
    if settings.device != "cpu":
        return False
    if settings.engine == "gigaam":
        from speaker_transcribe.runtime import gigaam_device

        return gigaam_device(settings) == "cpu"
    if settings.engine == "whisper":
        return settings.backend != "mlx"
    if settings.engine == "parakeet":
        from speaker_transcribe.runtime import parakeet_backend

        return parakeet_backend() == "onnx"
    return settings.engine in ("cohere", "sensevoice", "canary", "voxtral")


def parallel_diarization_enabled(settings: Settings) -> bool:
    """Whether diarization runs alongside transcription instead of before it.

    It needs the killable transcription worker process (`stall_timeout > 0`), so
    the two never share one process's PyTorch thread settings. `auto` turns it on
    only when diarization uses an accelerator while ASR uses the CPU, the case
    that was measured; two CPU-bound or two GPU-bound stages may just compete.
    """
    mode = settings.parallel_diarization
    if not settings.diarize or mode == "off" or settings.stall_timeout <= 0:
        return False
    if mode == "on":
        return True
    return settings.diarization_device != "cpu" and asr_runs_on_cpu(settings)


def _transcribe_while_diarizing(
    wav_path: Path,
    settings: Settings,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None,
    regions: list[tuple[float, float]] | None = None,
) -> list[TranscriptSegment]:
    """Diarize in a background thread while transcription runs, then attribute.

    The progress bar follows transcription while it runs and diarization after;
    log messages from both stages arrive as they happen.
    """
    from speaker_transcribe.diarization import diarize

    box: dict = {}
    cancel = threading.Event()
    transcribing = threading.Event()
    transcribing.set()

    def bar(stage: str, frac: float, eta: float | None) -> None:
        if cancel.is_set():
            raise _DiarizationCancelled()
        if on_progress and not transcribing.is_set():
            on_progress(stage, frac, eta)

    def run() -> None:
        try:
            box["result"] = diarize(wav_path, settings, progress, bar)
        except BaseException as exc:  # noqa: BLE001 — re-raised on the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=run, name="diarization", daemon=True)
    thread.start()

    def wait_for_diarization() -> tuple[list[dict], dict]:
        transcribing.clear()
        if thread.is_alive():
            log(progress, "Waiting for diarization to finish…")
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["result"]

    try:
        return _transcribe_all(
            wav_path,
            settings,
            [],
            {},
            progress,
            on_progress,
            diarization=wait_for_diarization,
            regions=regions,
        )
    except BaseException:
        cancel.set()
        thread.join()
        raise


def run_pipeline(
    settings: Settings,
    progress: ProgressFn | None = None,
    on_progress: ProgressBarFn | None = None,
) -> list[TranscriptSegment]:
    """End-to-end: prepare audio, diarize, transcribe, attribute speakers."""
    with tempfile.TemporaryDirectory(prefix="spk_") as tmp:
        result = None
        if settings.channels != "mix":
            result = _transcribe_channels(settings, Path(tmp), progress, on_progress)
        if result is not None:
            return _finish(result, settings, progress)
        wav_path = Path(tmp) / "input.wav"
        log(progress, "Preparing audio…")
        prepare_audio(
            settings.input_path,
            wav_path,
            start=settings.start,
            duration=settings.duration,
        )

        # Keep a single speaker map on the original timeline across all speech spans.
        regions = _detect_speech(wav_path, settings, progress)
        if regions == []:
            return _finish([], settings, progress)
        if parallel_diarization_enabled(settings):
            log(progress, "Diarizing and transcribing at the same time…")
            result = _transcribe_while_diarizing(wav_path, settings, progress, on_progress, regions)
        else:
            if settings.diarize:
                from speaker_transcribe.diarization import diarize

                diar, sp_map = diarize(wav_path, settings, progress, on_progress)
            else:
                log(progress, "Skipping diarization — transcription only.")
                diar, sp_map = [], {}
            result = _transcribe_all(
                wav_path, settings, diar, sp_map, progress, on_progress, regions=regions
            )

        if not settings.diarize:
            for seg in result:
                seg.speaker = "Speaker 1"
    return _finish(result, settings, progress)


def _finish(result, settings: Settings, progress) -> list[TranscriptSegment]:
    if settings.dictionary:
        from speaker_transcribe.vocabulary import apply

        apply(result, settings.dictionary)
    if settings.start:
        for seg in result:
            seg.shift(settings.start)

    log(progress, f"Done — {len(result)} transcript segment(s).")
    return result


def _transcribe_channels(settings: Settings, folder: Path, progress, on_progress):
    """One speaker per channel; None when the file should be mixed and diarized."""
    from dataclasses import replace

    from speaker_transcribe import channels
    from speaker_transcribe.audio import read_wav_samples

    count = channels.channel_count(settings.input_path)
    if count < 2:
        if settings.channels == "split":
            log(progress, "Mono recording: nothing to split; using the normal pipeline.")
        return None
    log(progress, "Preparing both channels…")
    left_path, right_path = channels.extract_channels(settings, folder)
    left, right = read_wav_samples(left_path), read_wav_samples(right_path)
    if settings.channels == "auto":
        separate, reason = channels.looks_like_separate_speakers(left, right)
        if not separate:
            log(progress, f"Mixing channels: {reason}.")
            return None
        log(progress, f"Transcribing channels separately: {reason}.")
    one_speaker = replace(settings, diarize=False)
    result: list[TranscriptSegment] = []
    sides = ((left, right, channels.LABELS[0]), (right, left, channels.LABELS[1]))
    for index, (own, other, label) in enumerate(sides, 1):
        gated = channels.write_wav(folder / f"gated{index}.wav", channels.gate_bleed(own, other))
        log(progress, f"Channel {index} of 2 ({label})…")
        segments = _transcribe_all(
            gated,
            one_speaker,
            [],
            {},
            progress,
            on_progress,
            regions=_detect_speech(gated, one_speaker, progress),
        )
        dropped = 0
        for seg in segments:
            if channels.mostly_bleed(own, other, seg.start, seg.end):
                dropped += 1
                continue
            seg.speaker = label
            result.append(seg)
        if dropped:
            log(progress, f"Dropped {dropped} echo segment(s) from channel {index}.")
    result.sort(key=lambda seg: (seg.start, seg.end))
    return result

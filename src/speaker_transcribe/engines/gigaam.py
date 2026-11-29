"""GigaAM v4 (official PyTorch) and v2/v3 (ONNX Runtime)."""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from speaker_transcribe import gigaam_v4
from speaker_transcribe.audio import get_ffmpeg, read_wav_samples, slice_wav
from speaker_transcribe.catalog import (
    GIGAAM_FILES,
    GIGAAM_MODELS,
    ONNX_QUANTIZATION,
    VAD_FILES,
    VAD_REPO,
    gigaam_repo_for,
)
from speaker_transcribe.config import Settings
from speaker_transcribe.engines.common import (
    ProgressBarFn,
    ProgressFn,
    cached_model,
    log,
    module_available,
)
from speaker_transcribe.engines.onnx import SAMPLE_RATE, speech_pieces, transcribe_onnx
from speaker_transcribe.hub import ensure_repo_downloaded
from speaker_transcribe.transcript import TranscriptSegment, split_by_speaker


@cache
def _ffmpeg_runtime() -> TemporaryDirectory | None:
    """Make the bundled executable visible to the SDK's hardcoded `ffmpeg` call.

    Keep its directory alive for the process lifetime, including concurrent
    calls. This preserves the launchers' setup without system installations.
    """
    if shutil.which("ffmpeg"):
        return None
    executable = get_ffmpeg()
    directory = TemporaryDirectory(prefix="gigaam-ffmpeg-")
    alias = Path(directory.name) / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    try:
        alias.symlink_to(executable)
    except OSError:  # Windows may not allow symlinks for the current user.
        shutil.copy2(executable, alias)
    os.environ["PATH"] = directory.name + os.pathsep + os.environ.get("PATH", "")
    return directory


def transcribe(
    wav_path: Path,
    settings: Settings,
    diar: list[dict],
    sp_map: dict,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
) -> Iterator[TranscriptSegment]:
    """Transcribe using the selected generation's backend and word timestamps."""
    if not module_available("onnx_asr"):
        raise RuntimeError("GigaAM needs the onnx-asr package. Install it with: uv sync")
    model_name = settings.whisper_model
    if model_name not in GIGAAM_MODELS:
        model_name = next(iter(GIGAAM_MODELS))
    log(progress, f"Loading GigaAM model ({model_name})…")
    if model_name in gigaam_v4.MODEL_FILES:
        yield from _transcribe_v4(
            model_name, wav_path, settings, diar, sp_map, progress, on_progress
        )
        return
    ensure_repo_downloaded(gigaam_repo_for(model_name), on_progress, GIGAAM_FILES[model_name])
    ensure_repo_downloaded(VAD_REPO, on_progress, VAD_FILES)
    yield from transcribe_onnx(
        model_name, ONNX_QUANTIZATION, "GigaAM", wav_path, diar, sp_map, progress, on_progress
    )


def _transcribe_v4(model_name, wav_path, settings, diar, sp_map, progress, on_progress):
    import time

    if not module_available("gigaam"):
        raise RuntimeError("GigaAM v4 needs the official gigaam package. Install it with: uv sync")
    import gigaam

    _ffmpeg_runtime()
    gigaam_v4.download_model(model_name, on_progress)
    ensure_repo_downloaded(VAD_REPO, on_progress, VAD_FILES)
    # v4 supports CPU and CUDA. Keep MPS out until its operators are validated.
    device = "cuda" if settings.device == "cuda" else "cpu"
    name = model_name.removeprefix("gigaam-").replace("-", "_")
    model = cached_model(
        ("gigaam", name, device),
        lambda: gigaam.load_model(name, device=device, download_root=str(gigaam_v4.cache_dir())),
    )
    if on_progress:
        on_progress("Transcribing (finding speech)", 0.0, None)
    spans = speech_pieces(read_wav_samples(wav_path))
    log(progress, f"Transcribing {len(spans)} speech piece(s) with GigaAM v4 ({device})…")
    started = time.monotonic()
    with TemporaryDirectory(prefix="gigaam-v4-") as tmp:
        piece = Path(tmp) / "piece.wav"
        for index, (lo, hi) in enumerate(spans, 1):
            start, end = lo / SAMPLE_RATE, hi / SAMPLE_RATE
            slice_wav(wav_path, piece, start, end)
            # Public v4 API returns both heads. Use the formatted transcription.
            result = model.transcribe(str(piece), word_timestamps=True, language=settings.language)
            result = result["e2e"]
            text = result.text.strip()
            if text:
                words = [(start + w.start, start + w.end, w.text) for w in result.words or []]
                yield from split_by_speaker(start, end, text, words, diar, sp_map)
            if on_progress:
                fraction = index / len(spans)
                elapsed = time.monotonic() - started
                on_progress("Transcribing", fraction, elapsed / fraction - elapsed)
    if on_progress:
        on_progress("Transcribing", 1.0, 0.0)

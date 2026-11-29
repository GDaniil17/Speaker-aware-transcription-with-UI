"""GigaAM v4 (official PyTorch) and v2/v3 (ONNX Runtime)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from speaker_transcribe import gigaam_v4
from speaker_transcribe.audio import read_wav_samples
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
from speaker_transcribe.runtime import is_apple_silicon, perf_cores
from speaker_transcribe.transcript import TranscriptSegment, split_by_speaker

_CPU_THREADS_LOCK = RLock()


@contextmanager
def _cpu_threads(device: str, workers: int = 1):
    """Avoid small-operation thread overhead on Apple CPUs; restore on exit."""
    import torch

    # Serialize GigaAM runs in this process while changing PyTorch's global
    # thread setting. The pool below only decodes; it never changes the setting.
    with _CPU_THREADS_LOCK:
        previous = torch.get_num_threads()
        limit = device == "cpu" and (is_apple_silicon() or workers > 1) and previous != 1
        if limit:
            torch.set_num_threads(1)
        try:
            yield
        finally:
            if limit:
                torch.set_num_threads(previous)


def _ordered_decode(decode, spans, workers):
    """Bound queued results while yielding in input order, including on close."""
    if workers == 1:
        yield from map(decode, spans)
        return
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gigaam")
    pending = deque()
    source = iter(spans)
    try:
        for span in source:
            pending.append(pool.submit(decode, span))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        # Finish running work before restoring PyTorch's global thread count.
        pool.shutdown(wait=True, cancel_futures=True)


def _decode_e2e(model, samples, device: str, language: str | None):
    """Use the pinned SDK's tensor API and the same timestamp calculation.

    Its public file API starts FFmpeg and decodes both heads for each piece.
    Calling the shared forward/head helpers preserves E2E output without those
    costs. Keep this adapter covered when updating the pinned GigaAM revision.
    """
    import torch

    with torch.inference_mode():
        waveform = torch.from_numpy(samples).unsqueeze(0).to(device)
        lengths = torch.tensor([len(samples)], dtype=torch.long, device=device)
        encoded, encoded_lengths = model.forward(waveform, lengths, language)
        return model._decode_head(
            model.heads["e2e"],
            model.decodings["e2e"],
            encoded,
            encoded_lengths,
            lengths,
            word_timestamps=True,
        )[0]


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
    samples = read_wav_samples(wav_path)
    spans = speech_pieces(samples)
    workers = 1
    if device == "cpu":
        workers = settings.gigaam_workers or (min(8, perf_cores()) if is_apple_silicon() else 1)
        workers = min(workers, max(1, len(spans)))
    log(
        progress,
        f"Transcribing {len(spans)} speech piece(s) with GigaAM v4 "
        f"({device}, {workers} worker(s))…",
    )

    def decode(span):
        lo, hi = span
        start, end = lo / SAMPLE_RATE, hi / SAMPLE_RATE
        # Match slice_wav's time-to-frame rounding from the former file path.
        first, last = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
        text, timed_words = _decode_e2e(model, samples[first:last], device, settings.language)
        return start, end, text, timed_words

    started = time.monotonic()
    with _cpu_threads(device, workers):
        results = _ordered_decode(decode, spans, workers)
        try:
            yield from _emit_results(results, len(spans), diar, sp_map, on_progress, started)
        finally:
            results.close()
    if on_progress:
        on_progress("Transcribing", 1.0, 0.0)


def _emit_results(results, total, diar, sp_map, on_progress, started):
    import time

    for index, (start, end, text, timed_words) in enumerate(results, 1):
        text = text.strip()
        if text:
            words = [(start + w.start, start + w.end, w.text) for w in timed_words or []]
            yield from split_by_speaker(start, end, text, words, diar, sp_map)
        if on_progress:
            fraction = index / total
            elapsed = time.monotonic() - started
            on_progress("Transcribing", fraction, elapsed / fraction - elapsed)

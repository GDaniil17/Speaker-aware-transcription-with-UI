"""GigaAM v4 and Multilingual-v2 (official PyTorch) and v2/v3 (ONNX Runtime).

v4 and Multilingual-v2 share one optimized path (`_transcribe_pytorch`): audio
decoded once in memory, only the E2E head decoded, one PyTorch thread per piece
and bounded parallel workers on Apple CPUs.
"""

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
    GIGAAM_VERSIONS,
    ONNX_QUANTIZATION,
    VAD_FILES,
    VAD_REPO,
    gigaam_languages,
    gigaam_repo_for,
    gigaam_version,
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
from speaker_transcribe.runtime import gigaam_device, is_apple_silicon, perf_cores
from speaker_transcribe.transcript import TranscriptSegment, split_by_speaker

_CPU_THREADS_LOCK = RLock()
# GPU batching: encode up to `batch` speech pieces per call, sorted by length
# within a window of WINDOW_BATCHES batches so padding stays small and results
# keep their order (a 128-piece window was as fast as one global sort on a
# 10-minute recording). Batch 8 was fastest on an M4 Pro (1, 8, 16 and 32 were
# measured). CUDA stays serial unless `gigaam_batch` asks for batches: it has not
# been measured there yet (scripts/batch_transcribe.py does).
MPS_BATCH = 8
WINDOW_BATCHES = 16


def gpu_batch_size(device: str, requested: int) -> int:
    """Pieces per encoder call: `requested`, or 0 for the measured default."""
    if device == "cpu":
        return 1
    if requested:
        return requested
    return MPS_BATCH if device == "mps" else 1


@contextmanager
def _cpu_threads(device: str, workers: int = 1):
    """Avoid small-operation thread overhead on Apple CPUs; restore on exit."""
    import torch

    # Serialize GigaAM runs in this process while changing PyTorch's global
    # thread setting. The pool below only decodes; it never changes the setting.
    with _CPU_THREADS_LOCK:
        previous = torch.get_num_threads()
        # MPS runs the RNN-T loop on the CPU, where small steps favour one thread too.
        limit = (
            not device.startswith("cuda") and (is_apple_silicon() or workers > 1) and previous != 1
        )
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


def _decode_e2e_batch(model, pieces, language: str | None):
    """Encode padded pieces on the model's GPU, decode the E2E head where it lives.

    On MPS `_load_pytorch` keeps the heads on the CPU: the RNN-T loop runs one
    small step per token, which the Apple GPU does slowly. On CUDA they stay on
    the GPU, as in the SDK.
    """
    import torch

    with torch.inference_mode():
        tensors = [torch.from_numpy(piece) for piece in pieces]
        lengths = torch.tensor([len(piece) for piece in pieces], dtype=torch.long)
        waveform = torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True)
        device = model._device
        encoded, encoded_lengths = model.forward(waveform.to(device), lengths.to(device), language)
        head = model.heads["e2e"]
        weight = next(head.parameters(), None)
        target = weight.device if weight is not None else torch.device("cpu")
        return model._decode_head(
            head,
            model.decodings["e2e"],
            encoded.float().to(target),
            encoded_lengths.to(target),
            lengths,
            word_timestamps=True,
        )


def _windowed_batches(decode_batch, spans, batch_size: int = MPS_BATCH):
    """Yield per-span results in input order, batching similar lengths per window."""
    spans = list(spans)
    window_size = WINDOW_BATCHES * batch_size
    for offset in range(0, len(spans), window_size):
        window = spans[offset : offset + window_size]
        order = sorted(range(len(window)), key=lambda i: window[i][1] - window[i][0])
        results = [None] * len(window)
        for k in range(0, len(order), batch_size):
            batch = order[k : k + batch_size]
            for i, result in zip(batch, decode_batch([window[i] for i in batch]), strict=True):
                results[i] = result
        yield from results


def _load_pytorch(gigaam, name: str, device: str):
    model = gigaam.load_model(name, device=device, download_root=str(gigaam_v4.cache_dir()))
    if device == "mps":
        model.heads.to("cpu")
    return model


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
        yield from _transcribe_pytorch(
            model_name, wav_path, settings, diar, sp_map, progress, on_progress
        )
        return
    ensure_repo_downloaded(gigaam_repo_for(model_name), on_progress, GIGAAM_FILES[model_name])
    ensure_repo_downloaded(VAD_REPO, on_progress, VAD_FILES)
    yield from transcribe_onnx(
        model_name, ONNX_QUANTIZATION, "GigaAM", wav_path, diar, sp_map, progress, on_progress
    )


def _model_language(model_name: str, language: str | None, progress) -> str | None:
    """The SDK raises on a tag the checkpoint lacks; fall back to auto-detection."""
    if language is None or language in gigaam_languages(model_name):
        return language
    log(progress, f"{model_name} does not support language '{language}'; detecting it instead.")
    return None


def _transcribe_pytorch(model_name, wav_path, settings, diar, sp_map, progress, on_progress):
    import time

    label = GIGAAM_VERSIONS[gigaam_version(model_name)]
    if not module_available("gigaam"):
        raise RuntimeError(f"{label} needs the official gigaam package. Install it with: uv sync")
    import gigaam

    gigaam_v4.download_model(model_name, on_progress)
    ensure_repo_downloaded(VAD_REPO, on_progress, VAD_FILES)
    device = gigaam_device(settings)
    name = gigaam_v4.sdk_name(model_name)
    language = _model_language(model_name, settings.language, progress)
    model = cached_model(("gigaam", name, device), lambda: _load_pytorch(gigaam, name, device))
    if on_progress:
        on_progress("Transcribing (finding speech)", 0.0, None)
    samples = read_wav_samples(wav_path)
    # Pre-filtered regions already contain speech. Only long regions still
    # require the engine's own subdivision into short decoding windows.
    if settings.silence_filter != "off" and len(samples) <= 20 * SAMPLE_RATE:
        spans = [(0, len(samples))]
    else:
        spans = speech_pieces(samples)
    workers = 1
    if device == "cpu":
        workers = settings.gigaam_workers or (min(8, perf_cores()) if is_apple_silicon() else 1)
        workers = min(workers, max(1, len(spans)))
    batch_size = gpu_batch_size(device, settings.gigaam_batch)
    schedule = f"batches of up to {batch_size}" if batch_size > 1 else f"{workers} worker(s)"
    log(
        progress,
        f"Transcribing {len(spans)} speech piece(s) with {label} ({device}, {schedule})…",
    )

    def bounds(span):
        lo, hi = span
        start, end = lo / SAMPLE_RATE, hi / SAMPLE_RATE
        # Match slice_wav's time-to-frame rounding from the former file path.
        return start, end, int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)

    def decode(span):
        start, end, first, last = bounds(span)
        text, timed_words = _decode_e2e(model, samples[first:last], device, language)
        return start, end, text, timed_words

    def decode_batch(batch):
        cut = [bounds(span) for span in batch]
        pieces = [samples[first:last] for _, _, first, last in cut]
        decoded = _decode_e2e_batch(model, pieces, language)
        return [
            (start, end, text, words)
            for (start, end, _, _), (text, words) in zip(cut, decoded, strict=True)
        ]

    started = time.monotonic()
    with _cpu_threads(device, workers):
        if batch_size > 1:
            results = _windowed_batches(decode_batch, spans, batch_size)
        else:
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

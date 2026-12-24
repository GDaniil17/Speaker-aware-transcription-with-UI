"""Cohere Transcribe 2 and Nano with native timestamp alignment."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from speaker_engine.audio import read_wav_samples
from speaker_engine.chunking import frame_energy, quiet_spans
from speaker_engine.config import Settings
from speaker_engine.engines.common import (
    MAX_REPEATS,
    ProgressBarFn,
    ProgressFn,
    cached_model,
    collapse_text,
    log,
    repeat_key,
)
from speaker_engine.hub import ensure_repo_downloaded, local_repo_snapshot
from speaker_engine.model_downloads import model_repos
from speaker_engine.runtime import engine_available
from speaker_engine.transcript import TranscriptSegment, emit_segment, timed_groups

# Longest repeated unit, in timed fragments, that the loop guard looks for.
MAX_UNIT_FRAGMENTS = 12
SAMPLE_RATE = 16000
# Windows decoded in one generate call on Apple GPU. Nano on an M4 Pro: x1.75
# over one window at a time, with the same text. The 2B model gains nothing on
# a 24 GB Mac with apps open: a batch's peak pushes ~10 GB into swap. On CPU a
# batch is no faster, so other devices keep one window per call.
MPS_WINDOW_BATCH = {"cohere-transcribe-2.0-nano": 8}


def window_batch(device: str, model: str) -> int:
    return MPS_WINDOW_BATCH.get(model, 1) if device.startswith("mps") else 1


def window_samples(samples, start: float, end: float):
    """The `[start, end)` cut of a window, on the same sample bounds as `slice_wav`."""
    first = min(max(int(start * SAMPLE_RATE), 0), len(samples))
    last = min(max(int(end * SAMPLE_RATE), first), len(samples))
    return samples[first:last]


def load_model(settings: Settings, progress=None, on_progress=None):
    """Load or reuse the processor and model without decoding any audio."""
    if not engine_available("cohere"):
        raise RuntimeError(
            "Cohere Transcribe 2 requires Transformers 5.27+. Restart Speaker Live."
        )

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    [(repo, files)] = model_repos("cohere", settings.whisper_model)
    device = settings.device
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    def load():
        log(progress, f"Loading {settings.whisper_model}…")
        ensure_repo_downloaded(repo, on_progress, allow_patterns=files)
        snapshot = local_repo_snapshot(repo, required="model.safetensors")
        if snapshot is None:
            raise RuntimeError(f"Could not locate the downloaded weights for {repo}")
        processor = AutoProcessor.from_pretrained(snapshot)
        if device == "cpu":
            from speaker_engine.engines.cohere_cpu import optimize, use_int8

            int8 = use_int8()
            log(progress, f"Optimizing for this processor ({'int8' if int8 else 'float32'})…")
            model = AutoModelForSpeechSeq2Seq.from_pretrained(snapshot, dtype=torch.bfloat16)
            return processor, optimize(model.eval(), int8)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(snapshot, dtype=dtype).to(device)
        return processor, model.eval()

    return cached_model(("cohere", repo, device), load)


def transcribe(
    wav_path: Path,
    settings: Settings,
    diar: list[dict],
    sp_map: dict,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
) -> Iterator[TranscriptSegment]:
    import torch

    device = settings.device
    processor, model = load_model(settings, progress, on_progress)
    samples = read_wav_samples(wav_path)
    spans = quiet_spans(frame_energy(wav_path), len(samples) / SAMPLE_RATE)
    batch = window_batch(device, settings.whisper_model)
    for first in range(0, len(spans), batch):
        if on_progress:
            on_progress("Transcribing", first / len(spans), None)
        group = spans[first : first + batch]
        clips = [window_samples(samples, start, end) for start, end in group]
        inputs = processor.apply_transcription_request(
            clips if len(clips) > 1 else clips[0],
            language=settings.language,
            transcript_mode="verbatim",
        ).to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs, return_alignment_logits=True)
        texts = processor.decode(outputs.sequences, skip_special_tokens=True)
        alignments = processor.align_word_timestamps(
            texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=settings.language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        if batch > 1:
            # Batches pad to different lengths, and the MPS allocator keeps every
            # freed block: without this Nano held 7.4 GB instead of 3.2 GB.
            torch.mps.empty_cache()
        for (start, end), alignment in zip(group, alignments, strict=True):
            yield from _window_segments(alignment, start, end, diar, sp_map)

    if on_progress:
        on_progress("Transcribing", 1.0, 0.0)


def _window_segments(
    alignment: dict, start: float, end: float, diar: list[dict], sp_map: dict
) -> Iterator[TranscriptSegment]:
    words = collapse_repeats(_timed_fragments(alignment["text"], alignment["chunks"], start, end))
    if not words:
        seg = emit_segment(start, end, collapse_text(alignment["text"]), diar, sp_map)
        if seg:
            yield seg
        return
    for left, right, text, timings in timed_groups(words, join="".join):
        seg = emit_segment(left, right, text, diar, sp_map, timings)
        if seg:
            yield seg


def _timed_fragments(
    text: str, chunks: list[dict], start: float, end: float
) -> list[tuple[float, float, str]]:
    """Use the original spacing and carry punctuation and untimed text forward."""
    positions = []
    cursor = 0
    for chunk in chunks:
        token = chunk["text"].strip()
        position = text.find(token, cursor)
        if position < 0:
            return []
        positions.append(position)
        cursor = position + len(token)

    words = []
    for index, chunk in enumerate(chunks):
        left, right = chunk["timestamp"]
        first = positions[index] if index else 0
        last = positions[index + 1] if index + 1 < len(positions) else len(text)
        words.append((min(start + left, end), min(start + right, end), text[first:last]))
    return words


def collapse_repeats(
    words: list[tuple[float, float, str]],
    keep: int = MAX_REPEATS,
    max_unit: int = MAX_UNIT_FRAGMENTS,
) -> list[tuple[float, float, str]]:
    """Cut a decoder loop down to `keep` copies of the repeated fragments.

    Fragments compare without punctuation and spacing, so `おや。` repeats
    `おや`. A repeat run is only cut when it goes past `keep` copies: three
    laughs stay, a fiftieth `さ` goes.
    """
    keys = [repeat_key(word[2]) for word in words]
    result = []
    index = 0
    while index < len(words):
        for unit in range(1, min(max_unit, (len(words) - index) // (keep + 1)) + 1):
            pattern = keys[index : index + unit]
            if not "".join(pattern):
                continue
            copies = 1
            while keys[index + copies * unit : index + (copies + 1) * unit] == pattern:
                copies += 1
            if copies > keep:
                result.extend(words[index : index + keep * unit])
                index += copies * unit
                break
        else:
            result.append(words[index])
            index += 1
    return result

"""Cohere Transcribe 2 and Nano with native timestamp alignment."""

from __future__ import annotations

import re
import tempfile
import unicodedata
from collections.abc import Iterator
from pathlib import Path

from speaker_transcribe.audio import read_wav_samples, slice_wav, wav_duration
from speaker_transcribe.config import Settings
from speaker_transcribe.engines.common import ProgressBarFn, ProgressFn, cached_model, log
from speaker_transcribe.hub import ensure_repo_downloaded, local_repo_snapshot
from speaker_transcribe.model_downloads import model_repos
from speaker_transcribe.runtime import engine_available
from speaker_transcribe.transcript import TranscriptSegment, emit_segment, group_words

# Seconds of audio per decode request. On a Japanese anime episode with music
# under the dialogue, 28 s windows cut CER from 44 % to 34 % against 120 s
# windows: long requests let the decoder lock into a repeated syllable for the
# rest of the window. Each window ends at the quietest moment between the
# shortest and the longest length, so a cut rarely lands inside a word.
WINDOW_SECONDS = 28.0
SHORTEST_WINDOW = 20.0
# Energy is measured in frames of this many seconds and averaged over
# QUIET_SPAN, so a pause wins over the gap between two syllables.
FRAME_SECONDS = 0.02
QUIET_SPAN = 0.3
# A window never leaves less than this much audio after it.
MIN_TAIL = 2.0

# A run of the same fragment sequence longer than this is a decoder loop.
MAX_REPEATS = 3
# Longest repeated unit, in timed fragments, that the loop guard looks for.
MAX_UNIT_FRAGMENTS = 12

_IGNORED = re.compile(r"[\W_]+")


def transcribe(
    wav_path: Path,
    settings: Settings,
    diar: list[dict],
    sp_map: dict,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
) -> Iterator[TranscriptSegment]:
    if not engine_available("cohere"):
        raise RuntimeError(
            "Cohere Transcribe 2 requires Transformers 5.27+. Run make install-cohere."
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
        model = AutoModelForSpeechSeq2Seq.from_pretrained(snapshot, dtype=dtype).to(device)
        return processor, model.eval()

    processor, model = cached_model(("cohere", repo, device), load)
    duration = wav_duration(wav_path)
    spans = quiet_spans(frame_energy(wav_path), duration)
    with tempfile.TemporaryDirectory(prefix="cohere_") as tmp:
        for index, (start, end) in enumerate(spans):
            if on_progress:
                on_progress("Transcribing", index / len(spans), None)
            path = (
                wav_path
                if (start, end) == (0.0, duration)
                else slice_wav(wav_path, Path(tmp) / "window.wav", start, end)
            )
            inputs = processor.apply_transcription_request(
                read_wav_samples(path), language=settings.language, transcript_mode="verbatim"
            ).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                outputs = model.generate(**inputs, return_alignment_logits=True)
            texts = processor.decode(outputs.sequences, skip_special_tokens=True)
            [alignment] = processor.align_word_timestamps(
                texts,
                outputs.alignment_logits,
                inputs["attention_mask"],
                language=settings.language,
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            words = collapse_repeats(
                _timed_fragments(alignment["text"], alignment["chunks"], start, end)
            )
            if not words:
                seg = emit_segment(start, end, collapse_text(alignment["text"]), diar, sp_map)
                if seg:
                    yield seg
                continue
            for left, right, text in group_words(words, join="".join):
                seg = emit_segment(left, right, text, diar, sp_map)
                if seg:
                    yield seg

    if on_progress:
        on_progress("Transcribing", 1.0, 0.0)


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


def frame_energy(wav_path: Path, frame: float = FRAME_SECONDS):
    """Mean square of each `frame`-second block of a 16 kHz mono s16 WAV."""
    import wave

    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        size = round(frame * wf.getframerate())
        energy = []
        while block := wf.readframes(size * 4096):
            samples = np.frombuffer(block, dtype=np.int16).astype(np.float32) / 32768.0
            usable = len(samples) // size * size
            energy.append((samples[:usable].reshape(-1, size) ** 2).mean(axis=1))
    return np.concatenate(energy) if energy else np.zeros(0, dtype=np.float32)


def quiet_spans(
    energy,
    duration: float,
    frame: float = FRAME_SECONDS,
    shortest: float = SHORTEST_WINDOW,
    longest: float = WINDOW_SECONDS,
) -> list[tuple[float, float]]:
    """Cover `[0, duration)` with windows that end at the quietest moment.

    Each window is between `shortest` and `longest` seconds long and ends at
    the minimum of the energy averaged over QUIET_SPAN; the last one takes
    whatever is left once that fits in `longest`.
    """
    import numpy as np

    width = max(round(QUIET_SPAN / frame), 1)
    smooth = np.convolve(energy, np.ones(width) / width, mode="same") if len(energy) else energy
    spans = []
    start = 0.0
    while duration - start > longest:
        low = round((start + shortest) / frame)
        high = round(min(start + longest, duration - MIN_TAIL) / frame)
        window = smooth[low : min(high, len(smooth)) + 1]
        cut = (low + int(np.argmin(window))) * frame if len(window) else start + longest
        spans.append((start, cut))
        start = cut
    if duration > start:
        spans.append((start, duration))
    return spans


def _key(text: str) -> str:
    return _IGNORED.sub("", unicodedata.normalize("NFKC", text))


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
    keys = [_key(word[2]) for word in words]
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


def collapse_text(text: str, keep: int = MAX_REPEATS) -> str:
    """The loop guard for text without timestamps: 1–12 characters repeated."""
    return re.sub(rf"(.{{1,12}}?)\1{{{keep},}}", lambda m: m.group(1) * keep, text)

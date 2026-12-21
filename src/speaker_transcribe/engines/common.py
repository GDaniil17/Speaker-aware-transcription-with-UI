"""Pieces every engine shares: progress callbacks and the loaded-model cache."""

from __future__ import annotations

import importlib.util
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator

from speaker_transcribe.transcript import TranscriptSegment

ProgressFn = Callable[[str], None]
ProgressBarFn = Callable[[str, float, float | None], None]


def log(progress: ProgressFn | None, msg: str) -> None:
    if progress:
        progress(msg)


# The loaded model, keyed by the settings that shape it. A chunked run calls the
# engine once per chunk, and reloading a large model every time would cost more
# than transcribing does. Only one entry is kept, so a model is never held in
# memory next to its replacement.
_MODEL_CACHE: dict[str, object] = {}


def cached_model(key: tuple, build: Callable[[], object]):
    """Return the model for `key`, reusing the previous one when it matches."""
    if _MODEL_CACHE.get("key") != key:
        _MODEL_CACHE.clear()
        _MODEL_CACHE["model"] = build()
        _MODEL_CACHE["key"] = key
    return _MODEL_CACHE["model"]


def module_available(name: str) -> bool:
    """True when a module can be imported (used to pick optional engine backends)."""
    return importlib.util.find_spec(name) is not None


# Decoder loops: a run of the same fragment longer than MAX_REPEATS is cut to
# MAX_REPEATS copies. On a Japanese anime episode Whisper turbo looped in 14 of
# 58 windows without it; one window emitted 880 characters.
MAX_REPEATS = 3
_IGNORED = re.compile(r"[\W_]+")


def repeat_key(text: str) -> str:
    """Text compared for repeats: NFKC, without punctuation and spaces."""
    return _IGNORED.sub("", unicodedata.normalize("NFKC", text))


def collapse_text(text: str, keep: int = MAX_REPEATS) -> str:
    """The loop guard for text without timestamps: 1–12 characters repeated."""
    return re.sub(rf"(.{{1,12}}?)\1{{{keep},}}", lambda m: m.group(1) * keep, text)


def guard_segments(
    segments: Iterable[TranscriptSegment], keep: int = MAX_REPEATS
) -> Iterator[TranscriptSegment]:
    """Collapse loops inside segments and drop a segment repeated past `keep`."""
    last, run = "", 0
    for seg in segments:
        text = collapse_text(seg.text, keep)
        key = repeat_key(text)
        run = run + 1 if key and key == last else 1
        last = key
        if run > keep:
            continue
        if text != seg.text:
            seg = TranscriptSegment(seg.start, seg.end, seg.speaker, text)
        yield seg

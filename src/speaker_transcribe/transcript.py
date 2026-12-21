"""Transcript segments and how they are attributed to speakers.

Every engine produces timed text; these helpers turn it into
`TranscriptSegment`s labelled with the diarization speaker it overlaps most.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field


@dataclass
class TranscriptSegment:
    """One transcribed chunk attributed to a speaker."""

    start: float
    end: float
    speaker: str
    text: str
    words: list[tuple[float, float, str]] | None = field(default=None, compare=False)

    def shift(self, offset):
        self.start += offset
        self.end += offset
        if self.words and offset:
            self.words = [(a + offset, b + offset, w) for a, b, w in self.words]


# Speaker of a segment whose attribution waits for diarization to finish.
PENDING_SPEAKER = "\x00pending"


class DeferredDiarization(list):
    """Passed as `diar` while diarization is still running.

    The helpers below then attribute nothing: they keep what attribution needs
    (times, the unstripped text and word timestamps) on `PendingSegment`s, and
    `attribute_pending` later runs the very same attribution on them.
    """


@dataclass
class PendingSegment(TranscriptSegment):
    """A segment kept for attribution after diarization (see `DeferredDiarization`).

    `words` is None when the engine attributed the whole segment by its times
    (`speaker_for`), and the word list when it called `split_by_speaker`.
    """

    words: list[tuple[float, float, str]] | None = None


def attribute_pending(
    start: float,
    end: float,
    text: str,
    words: list[tuple[float, float, str]] | None,
    diar: list[dict],
    sp_map: dict,
) -> Iterator[TranscriptSegment]:
    """Attribute one deferred segment exactly as the engine would have."""
    if words is None:
        yield TranscriptSegment(start, end, speaker_for(start, end, diar, sp_map), text)
    else:
        yield from split_by_speaker(start, end, text, words, diar, sp_map)


def speaker_for(seg_start: float, seg_end: float, diar: list[dict], sp_map: dict) -> str:
    """Attribute a transcription segment to the speaker with the most overlap."""
    if isinstance(diar, DeferredDiarization):
        return PENDING_SPEAKER
    best_speaker = "Unknown"
    best_overlap = 0.0
    for ds in diar:
        overlap = max(0.0, min(seg_end, ds["end"]) - max(seg_start, ds["start"]))
        if overlap > best_overlap:
            best_overlap = overlap
            best_speaker = sp_map[ds["speaker"]]
    return best_speaker


def emit_segment(
    start: float,
    end: float,
    text: str,
    diar: list[dict],
    sp_map: dict,
    timings=None,
) -> TranscriptSegment | None:
    """Build a speaker-attributed segment, or None when the text is empty."""
    text = (text or "").strip()
    if not text:
        return None
    if isinstance(diar, DeferredDiarization) and not timings:
        return PendingSegment(start, end, PENDING_SPEAKER, text)
    return TranscriptSegment(start, end, speaker_for(start, end, diar, sp_map), text, timings)


def split_by_speaker(
    start: float,
    end: float,
    text: str,
    words: list[tuple[float, float, str]],
    diar: list[dict],
    sp_map: dict,
) -> Iterator[TranscriptSegment]:
    """One recognised piece, split where diarization says the speaker changes.

    VAD cuts on silence, not on speaker turns, so a 20 s piece can hold a quick
    reply from the other person. Each word goes to the speaker it overlaps most;
    words with no overlap stay with the piece's main speaker.
    """
    if isinstance(diar, DeferredDiarization):
        yield PendingSegment(start, end, PENDING_SPEAKER, text, list(words or []))
        return
    main = speaker_for(start, end, diar, sp_map)
    if not diar or not words:
        seg = emit_segment(start, end, text, diar, sp_map)
        if seg:
            seg.words = words or None
            yield seg
        return
    runs: list[tuple[str, list[tuple[float, float, str]]]] = []
    for w_start, w_end, word in words:
        speaker = speaker_for(w_start, w_end, diar, sp_map)
        speaker = main if speaker == "Unknown" else speaker
        if runs and runs[-1][0] == speaker:
            runs[-1][1].append((w_start, w_end, word))
        else:
            runs.append((speaker, [(w_start, w_end, word)]))
    if len(runs) == 1:
        # One speaker throughout: keep the model's own text, punctuation and all.
        yield TranscriptSegment(start, end, runs[0][0], text, words)
        return
    for speaker, run in runs:
        yield TranscriptSegment(
            run[0][0], run[-1][1], speaker, join_tokens([w[2] for w in run]), run
        )


def join_tokens(tokens: list[str]) -> str:
    """Join ASR tokens into text — spaces for word tokens, none for CJK characters."""
    word_like = any(len(t.strip()) > 1 and t.strip().isalpha() for t in tokens)
    sep = " " if word_like else ""
    return sep.join(t.strip() for t in tokens if t.strip()).strip()


def timed_groups(
    words: list[tuple[float, float, str]],
    gap: float = 0.6,
    max_chars: int = 240,
    *,
    join: Callable[[list[str]], str] = join_tokens,
) -> Iterator[tuple[float, float, str, list[tuple[float, float, str]]]]:
    """Merge word/char timestamps into readable segments.

    Breaks on sentence-ending punctuation, a silence gap longer than `gap`
    seconds, or when a segment grows past `max_chars` characters.
    """
    cur: list[tuple[float, float, str]] = []

    def flush() -> Iterator[tuple[float, float, str, list[tuple[float, float, str]]]]:
        if cur:
            yield cur[0][0], cur[-1][1], join([w[2] for w in cur]), cur

    for i, w in enumerate(words):
        cur.append(w)
        text_so_far = "".join(x[2] for x in cur)
        ends_sentence = w[2].strip().endswith((".", "?", "!", "。", "？", "！", "…"))
        next_gap = words[i + 1][0] - w[1] if i + 1 < len(words) else 0.0
        if ends_sentence or next_gap > gap or len(text_so_far) >= max_chars:
            yield from flush()
            cur = []
    yield from flush()


def group_words(words, gap=0.6, max_chars=240, *, join=join_tokens):
    """Compatibility view for callers that only need line boundaries and text."""
    for start, end, text, _ in timed_groups(words, gap, max_chars, join=join):
        yield start, end, text

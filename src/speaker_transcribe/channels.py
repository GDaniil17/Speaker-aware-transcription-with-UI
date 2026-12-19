"""Two-channel call recordings: one speaker per channel, no diarization needed.

Many call recorders write the agent to one channel and the customer to the
other. Transcribing each channel on its own gives exact speaker turns and skips
pyannote. Each channel usually also carries a quiet copy of the other side
(echo or line crosstalk, "bleed"); frames where the other channel is much
louder are silenced before transcription so that speech is not written twice.

`channels` modes:
- mix: always mix down to mono and diarize (default; right for room recordings,
  where every speaker reaches both microphones).
- split: always transcribe the first two channels separately.
- auto: split only when the channels look like separate speakers (weakly
  correlated, both carrying sound); identical or near-identical channels are
  mixed as usual.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from speaker_transcribe.audio import get_ffmpeg

SAMPLE_RATE = 16000

CHANNEL_MODES = ("mix", "split", "auto")
LABELS = ("Speaker 1", "Speaker 2")  # left, right
# auto: split when |correlation| is below this. Separate-speaker calls correlate
# near 0 (only bleed is shared); duplicated or panned mono near 1.
SPLIT_MAX_CORRELATION = 0.5
# Both channels need sound: a silent side means mono audio in a stereo file.
MIN_CHANNEL_RMS = 10 ** (-50 / 20)
# Bleed gate: silence a frame of one channel when the other is this much louder
# (6 dB). Real bleed is usually 15-30 dB down; talking over each other keeps both.
BLEED_RATIO = 10 ** (-6 / 20)
FRAME_S = 0.02
# Keep this much around kept frames, so word edges are not clipped.
GATE_HOLD_S = 0.15


def channel_count(path: str | Path) -> int:
    """Audio channels of the first audio stream, from FFmpeg's stream summary."""
    result = subprocess.run(
        [get_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True
    )
    match = re.search(r"Audio: .*?, \d+ Hz, ([^,]+)", result.stderr)
    if not match:
        return 1
    layout = match.group(1).strip()
    if layout == "mono":
        return 1
    if layout == "stereo":
        return 2
    count = re.match(r"(\d+) channels", layout)
    return int(count.group(1)) if count else 2  # e.g. "2.1", "5.1"


def extract_channels(settings, folder: Path) -> tuple[Path, Path]:
    """Write the first two channels as 16 kHz mono WAVs, honouring start/duration."""
    paths = []
    for index in (0, 1):
        out = folder / f"channel{index + 1}.wav"
        cmd = [get_ffmpeg(), "-y"]
        if settings.start and settings.start > 0:
            cmd += ["-ss", str(settings.start)]
        if settings.duration and settings.duration > 0:
            cmd += ["-t", str(settings.duration)]
        cmd += ["-i", str(settings.input_path), "-vn", "-af", f"pan=mono|c0=c{index}",
                "-ar", str(SAMPLE_RATE), "-sample_fmt", "s16", str(out)]  # fmt: skip
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-2000:]}")
        paths.append(out)
    return paths[0], paths[1]


def looks_like_separate_speakers(left, right) -> tuple[bool, str]:
    """Decide `auto`: weakly correlated channels that both carry sound."""
    import numpy as np

    n = min(len(left), len(right))
    left, right = left[:n], right[:n]
    rms = [float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if n else 0.0
           for x in (left, right)]  # fmt: skip
    if min(rms) < MIN_CHANNEL_RMS:
        return False, "one channel is silent"
    step = max(1, n // 2_000_000)  # a subsample is plenty for a correlation
    a, b = left[::step].astype(np.float64), right[::step].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    correlation = float(np.dot(a, b) / denominator) if denominator else 1.0
    if abs(correlation) >= SPLIT_MAX_CORRELATION:
        return False, f"channels are similar (correlation {correlation:.2f})"
    return True, f"channels differ (correlation {correlation:.2f})"


def _frame_rms(samples, frame: int):
    import numpy as np

    count = len(samples) // frame
    framed = samples[: count * frame].astype(np.float64).reshape(count, frame)
    return np.sqrt(np.mean(np.square(framed), axis=1))


def gate_bleed(own, other):
    """Copy of `own` with frames silenced where `other` is much louder."""
    import numpy as np

    frame = int(FRAME_S * SAMPLE_RATE)
    n = min(len(own), len(other))
    own_rms, other_rms = _frame_rms(own[:n], frame), _frame_rms(other[:n], frame)
    keep = own_rms >= other_rms * BLEED_RATIO
    hold = int(GATE_HOLD_S / FRAME_S)
    if hold and keep.any():  # widen kept regions by `hold` frames on each side
        kernel = np.ones(2 * hold + 1)
        keep = np.convolve(keep.astype(float), kernel, mode="same") > 0
    mask = np.repeat(keep, frame)
    tail = keep[-1] if len(keep) else False  # the last partial frame follows the last frame
    mask = np.concatenate([mask, np.full(len(own) - len(mask), tail)])
    return (own * mask).astype(own.dtype)


def mostly_bleed(own, other, start: float, end: float) -> bool:
    """Whether a transcribed segment is louder on the other channel (an echo)."""
    import numpy as np

    lo, hi = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
    a, b = own[lo:hi].astype(np.float64), other[lo:hi].astype(np.float64)
    if not len(a) or not len(b):
        return False
    return float(np.sqrt(np.mean(a * a))) < float(np.sqrt(np.mean(b * b))) * BLEED_RATIO


def write_wav(path: Path, samples) -> Path:
    import wave

    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    return path

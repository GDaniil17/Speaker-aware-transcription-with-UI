"""Bounded-memory peak extraction for the full recording, including silence."""

import subprocess
from pathlib import Path

import numpy as np
import streamlit as st

from speaker_transcribe.audio import get_ffmpeg

MAX_PEAKS = 32768


def _peaks(pipe):
    # Start with 10 ms bins. Double the bin width when the buffer fills.
    width = 80
    bins = np.empty(2 * MAX_PEAKS, dtype=np.int16)
    count = 0
    while True:
        data = pipe.read(width * 2 * min(1024, len(bins) - count))
        if not data:
            break
        samples = np.frombuffer(data, dtype="<i2").astype(np.int32)
        samples = np.pad(samples, (0, -len(samples) % width))
        block = np.abs(samples.reshape(-1, width)).max(axis=1).clip(max=32767)
        bins[count : count + len(block)] = block
        count += len(block)
        if count == len(bins):
            bins[:MAX_PEAKS] = bins.reshape(-1, 2).max(axis=1)
            width *= 2
            count = MAX_PEAKS
    if not count:
        return []
    values = bins[:count].astype(float)
    return np.rint(255 * np.sqrt(values / max(1, values.max()))).astype(int).tolist()


@st.cache_data(max_entries=32, show_spinner=False)
def _extract(path: Path, modified: int, size: int):
    args = [
        get_ffmpeg(),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        peaks = _peaks(proc.stdout)
    return peaks if proc.returncode == 0 else []


def waveform(path: Path):
    try:
        stat = path.stat()
        return _extract(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, RuntimeError):
        return []


def discard_waveform(path: Path) -> None:
    """Evict only this recording's peaks while the source metadata is available."""
    stat = path.stat()
    _extract.clear(path, stat.st_mtime_ns, stat.st_size)

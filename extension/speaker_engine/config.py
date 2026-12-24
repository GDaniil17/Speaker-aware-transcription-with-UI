"""Settings for one transcription run, and environment defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass

from speaker_engine.catalog import DEFAULT_WHISPER_MODEL
from speaker_engine.chunking import DEFAULT_CHUNK_LADDER, DEFAULT_STALL_TIMEOUT
from speaker_engine.runtime import (
    auto_beam_size,
    detect_backend,
    detect_device,
    mps_available,
)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


@dataclass
class Settings:
    """All knobs for a single transcription run."""

    input_path: str = ""
    start: float = 0.0
    duration: float | None = None

    engine: str = "whisper"
    whisper_model: str = DEFAULT_WHISPER_MODEL
    language: str | None = None  # None = auto-detect

    translation_target: str | None = None
    diarize: bool = False
    backend: str = "auto"
    beam_size: int | None = None
    vad_filter: bool = True
    silence_filter: str = "off"  # optional pre-ASR detector: silero
    temperature: float | tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    condition_on_previous_text: bool = True
    dictionary: str = ""
    initial_prompt: str | None = None
    word_timestamps: bool = False
    compression_ratio_threshold: float | None = 2.4
    log_prob_threshold: float | None = -1.0
    no_speech_threshold: float | None = 0.6
    hallucination_silence_threshold: float | None = None
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    batch_size: int = 8
    chunk_length: int = 30
    cpu_threads: int = 0  # Whisper: 0 = up to eight performance/physical cores
    # Stall recovery. A run that makes no progress for `stall_timeout` seconds is
    # given up on and retried in chunks of `chunk_ladder[0]` seconds, then
    # `chunk_ladder[1]`, and so on. Set `stall_timeout` to 0 to never interrupt a
    # run (transcription then also stays in this process, as it used to).
    stall_timeout: float = DEFAULT_STALL_TIMEOUT
    chunk_fallback: bool = True
    chunk_ladder: tuple[float, ...] = DEFAULT_CHUNK_LADDER
    try_whole_file_first: bool = True
    skip_failed_chunks: bool = True

    device: str = ""
    compute_type: str = ""

    def __post_init__(self) -> None:
        if not self.device or not self.compute_type:
            dev, ct = detect_device()
            if not self.device and self.engine == "cohere" and dev == "cpu" and mps_available():
                dev = "mps"
            self.device = self.device or dev
            self.compute_type = self.compute_type or ct
        if self.backend == "auto":
            self.backend = detect_backend()
        if self.beam_size is None:
            self.beam_size = auto_beam_size(self.device, self.engine)

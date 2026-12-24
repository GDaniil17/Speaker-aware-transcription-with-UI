"""Where transcription runs: device and backend detection, installed engines."""

from __future__ import annotations

import importlib.util
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

from packaging.version import Version


def is_apple_silicon() -> bool:
    """True on an M-series Mac, where MLX can use the GPU."""
    return sys.platform == "darwin" and platform.machine() == "arm64"


def mlx_available() -> bool:
    """True when the mlx-whisper backend can be used (installed, Apple Silicon)."""
    return is_apple_silicon() and importlib.util.find_spec("mlx_whisper") is not None


def faster_whisper_available() -> bool:
    """True when the faster-whisper backend is installed."""
    return importlib.util.find_spec("faster_whisper") is not None


def detect_backend() -> str:
    """`mlx` on Apple Silicon when available, otherwise `faster-whisper`."""
    return "mlx" if mlx_available() else "faster-whisper"


def describe_runtime(backend: str, device: str, compute_type: str) -> str:
    """Short human label of where transcription will run."""
    if backend == "mlx":
        return "MLX (Apple Silicon GPU)"
    return f"faster-whisper · {device} ({compute_type})"


def detect_device() -> tuple[str, str]:
    """Best available (device, compute_type) for faster-whisper: cuda or cpu/int8."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def perf_cores() -> int:
    """Performance cores to run CPU models on.

    Apple Silicon efficiency cores only slow a pool of model threads down, so
    count the performance cores there; elsewhere use the physical cores.
    """
    for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
        try:
            out = subprocess.run(
                ["sysctl", "-n", key], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            if int(out) > 0:
                return int(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return max((os.cpu_count() or 2) // 2, 1)


def mps_available() -> bool:
    try:
        import torch

        return torch.backends.mps.is_available()
    except Exception:
        return False


def detect_diarization_device() -> str:
    """Best torch device for pyannote: cuda > mps (Apple GPU) > cpu."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


# Qwen3-ASR beam on auto: greedy. On a Japanese anime episode with background
# music beam 4 moved CER only 39.6 % -> 39.3 % and took 3.6x longer (612 s vs
# 168 s on an Apple GPU), so a larger beam is left to an explicit choice.
QWEN3_AUTO_BEAMS = 1


def auto_beam_size(device: str, engine: str = "whisper") -> int:
    """Beam size on auto: Qwen3-ASR greedy; Whisper 5 on CUDA, 1 (greedy) elsewhere."""
    if engine == "qwen3-asr":
        return QWEN3_AUTO_BEAMS
    return 5 if device.startswith("cuda") else 1


def hardware_profile() -> str:
    """Detected acceleration profile for recommendations: 'cuda', 'mlx', or 'cpu'."""
    if detect_device()[0] == "cuda":
        return "cuda"
    if is_apple_silicon():
        return "mlx"
    return "cpu"


def engine_available(engine: str) -> bool:
    """Whether the packages for `engine` are installed."""
    if engine == "whisper":
        return True
    if engine == "cohere":
        try:
            return Version(version("transformers")) >= Version("5.27")
        except PackageNotFoundError:
            return False
    return False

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


def gigaam_device(settings) -> str:
    """Where GigaAM's PyTorch models (v4, Multilingual-v2) run; ONNX models use the CPU.

    CUDA follows the ASR device. On Apple Silicon `auto` uses the GPU (MPS) only
    when diarization does not: there batched GPU decoding was 1.7x faster with
    identical text. With GPU diarization the CPU keeps the GPU free for it; sharing
    was 11% faster warm but 1.8x slower on a cold first run (see
    docs/gigaam-multilingual-v2-performance.md).
    """
    from speaker_transcribe import gigaam_v4

    if settings.engine != "gigaam" or settings.whisper_model not in gigaam_v4.MODEL_FILES:
        return "cpu"
    if settings.device.startswith("cuda"):
        return settings.device
    choice = settings.gigaam_device
    if choice == "auto":
        gpu_diarization = settings.diarize and settings.diarization_device != "cpu"
        choice = "cpu" if gpu_diarization else "mps"
    return "mps" if choice == "mps" and mps_available() else "cpu"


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


def parakeet_backend() -> str | None:
    """Backend Parakeet runs on: the fastest one installed, or None.

    'mlx' (parakeet-mlx, Apple Silicon GPU) and 'nemo' (NVIDIA NeMo, CUDA) are
    optional extras; 'onnx' (onnx-asr, CPU) is a core dependency, so Parakeet
    works without installing anything.
    """
    if is_apple_silicon() and importlib.util.find_spec("parakeet_mlx") is not None:
        return "mlx"
    if importlib.util.find_spec("nemo") is not None:
        return "nemo"
    if importlib.util.find_spec("onnx_asr") is not None:
        return "onnx"
    return None


PARAKEET_BACKEND_LABELS = {
    "mlx": "MLX (Apple Silicon GPU)",
    "nemo": "NeMo",
    "onnx": "ONNX (CPU)",
}


def parakeet_available() -> bool:
    """True when some Parakeet backend is installed (always, with the core deps)."""
    return parakeet_backend() is not None


def qwen3_asr_available() -> bool:
    """True when Qwen3-ASR and its Transformers major version are installed."""
    if importlib.util.find_spec("qwen_asr") is None:
        return False
    try:
        return Version(version("transformers")).major == 4
    except PackageNotFoundError:
        return False


def sensevoice_available() -> bool:
    """True when the funasr package (SenseVoice backend) is importable."""
    return importlib.util.find_spec("funasr") is not None


def gigaam_available() -> bool:
    """True when both GigaAM backends (v4 and v2/v3) are installed."""
    return all(importlib.util.find_spec(name) is not None for name in ("onnx_asr", "gigaam"))


def engine_available(engine: str) -> bool:
    """Whether the packages for `engine` are installed."""
    if engine in ("canary", "voxtral", "nemotron"):
        from speaker_transcribe.speech_env import ready

        return ready()
    if engine == "whisper":
        return True
    if engine == "parakeet":
        return parakeet_available()
    if engine == "qwen3-asr":
        return qwen3_asr_available()
    if engine == "cohere":
        try:
            return Version(version("transformers")) >= Version("5.27")
        except PackageNotFoundError:
            return False
    if engine == "sensevoice":
        return sensevoice_available()
    if engine == "gigaam":
        return gigaam_available()
    return False

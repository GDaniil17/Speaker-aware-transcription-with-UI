"""GigaAM VAD on ONNX Runtime, without the gigaam package and its dependencies.

`gigaam-vad.onnx` is exported by `GigaAMVAD.to_onnx` from GigaAM 1.0.0 (MIT, see
GigaAM-LICENSE). Features and windows repeat `gigaam.vad_utils.speech_probabilities`.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

RATE = 16000
HOP = 160
FFT = 320
STEP = 0.04
WINDOW = 1000  # feature frames in an independent 10-second window


@lru_cache(maxsize=1)
def load():
    import onnxruntime
    import torchaudio

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    model = Path(__file__).with_name("gigaam-vad.onnx")
    session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=RATE, n_mels=64, win_length=FFT, hop_length=HOP, n_fft=FFT, center=False
    )
    return session, mel


def speech_probs(samples):
    """Speech probability for every 40 ms of 16 kHz float audio."""
    import torch

    if len(samples) < FFT:
        return np.zeros(0, dtype=np.float32)
    session, mel = load()
    with torch.inference_mode():
        features = mel(torch.from_numpy(samples)[None]).clamp(1e-9, 1e9).log().numpy()
    result = []
    for start in range(0, features.shape[-1], WINDOW):
        part = features[..., start : start + WINDOW]
        lengths = np.array([part.shape[-1]], dtype=np.int64)
        [logits] = session.run(None, {"features": part, "lengths": lengths})
        result.append(1 / (1 + np.exp(-logits.reshape(-1))))
    return np.concatenate(result)


def speech_spans(samples, threshold=0.5, release=0.35, shortest=0.1):
    """Speech intervals in seconds. It ends where probability stays below `release`."""
    probs = speech_probs(samples)
    duration = len(samples) / RATE
    spans = []
    start = quiet = None
    for step, prob in enumerate([*probs.tolist(), *[0.0] * 3]):
        if prob >= threshold:
            quiet = None
            if start is None:
                start = step
        elif prob < release and start is not None:
            quiet = step if quiet is None else quiet
            if step - quiet >= 2:
                if (quiet - start) * STEP > shortest:
                    spans.append((start * STEP, min(quiet * STEP, duration)))
                start = quiet = None
    return spans

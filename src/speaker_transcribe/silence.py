"""Optional pre-ASR speech detection on prepared mono audio, in original seconds."""

from pathlib import Path

from speaker_transcribe.audio import read_wav_samples
from speaker_transcribe.chunking import merge_regions

RATE = 16000


def speech_regions(path: Path, detector: str) -> list[tuple[float, float]]:
    samples = read_wav_samples(path)
    duration = len(samples) / RATE
    if duration < 0.1:
        return []
    if detector == "silero":
        from importlib.util import find_spec

        if find_spec("onnx_asr"):
            import numpy as np

            from speaker_transcribe.engines.onnx import _silero_vad

            spans = next(
                _silero_vad().segment_batch(
                    samples[None, :],
                    np.array([len(samples)]),
                    RATE,
                    min_silence_duration_ms=800,
                    speech_pad_ms=200,
                    max_speech_duration_s=max(duration + 1, 1),
                )
            )
            return [(start / RATE, end / RATE) for start, end in spans]
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        options = VadOptions(min_silence_duration_ms=800, speech_pad_ms=200)
        return [
            (span["start"] / RATE, span["end"] / RATE)
            for span in get_speech_timestamps(samples, options)
        ]
    if detector != "gigaam":
        raise ValueError(f"Unknown silence filter: {detector}")

    import torch
    from gigaam.vad_utils import get_vad_model, speech_timestamps
    from huggingface_hub.constants import HF_HUB_OFFLINE

    root = Path.home() / ".cache" / "gigaam"
    if HF_HUB_OFFLINE and not (root / "vad.ckpt").is_file():
        raise RuntimeError("Offline mode: GigaAM VAD is not cached. Try Silero VAD.")
    with torch.inference_mode():
        model = get_vad_model("cpu")
        probs = model.speech_probs(torch.from_numpy(samples)).numpy()
    spans = speech_timestamps(probs, model.step_sec, duration, min_silence_duration=0.8)
    return merge_regions((max(0, a - 0.2), min(duration, b + 0.2)) for a, b in spans)

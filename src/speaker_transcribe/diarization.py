"""Speaker diarization with pyannote.audio."""

from __future__ import annotations

import threading
from pathlib import Path

from speaker_transcribe.audio import read_wav_samples
from speaker_transcribe.config import Settings
from speaker_transcribe.engines.common import ProgressBarFn, ProgressFn, log
from speaker_transcribe.hub import local_repo_snapshot


def _make_diarization_hook(progress: ProgressFn | None, on_progress: ProgressBarFn | None):
    """Adapt pyannote's hook protocol to our progress callbacks."""
    if not progress and not on_progress:
        return None

    last = {"step": None}

    def hook(step_name, step_artifact=None, file=None, completed=None, total=None):
        if completed is not None and total:
            frac = completed / max(total, 1)
            if on_progress:
                on_progress(f"Diarizing · {step_name}", frac, None)
            if progress and step_name != last["step"]:
                progress(f"Diarizing: {step_name}…")
                last["step"] = step_name

    return hook


def _shared_trunk_get_embeddings(pipeline, original):
    """Return a ``get_embeddings`` that runs the embedding trunk once per chunk.

    pyannote extracts one embedding per (chunk, local speaker) pair, passing the
    same 10-second waveform once for every local speaker. For WeSpeaker ResNet,
    only the final statistics pooling depends on the speaker mask: fbank
    extraction and the convolutional trunk are identical for all speakers of a
    chunk. This computes them once per chunk and pools each speaker's mask over
    the shared frames. Masks, the exclude-overlap fallback, weights and pooling
    are pyannote's own; only the redundant trunk passes are removed.
    """
    import math

    import numpy as np
    import torch

    def get_embeddings(file, binary_segmentations, exclude_overlap=False, hook=None):
        model = getattr(pipeline._embedding, "model_", None)
        if (
            pipeline.training
            or not hasattr(model, "forward_frames")
            or not hasattr(model, "forward_embedding")
            or getattr(model, "fbank_only", False)
        ):
            return original(file, binary_segmentations, exclude_overlap=exclude_overlap, hook=hook)

        duration = binary_segmentations.sliding_window.duration
        num_chunks, num_frames, num_speakers = binary_segmentations.data.shape
        data = binary_segmentations.data

        # Same mask selection as pyannote's SpeakerDiarization.get_embeddings.
        if exclude_overlap:
            min_num_samples = pipeline._embedding.min_num_samples
            num_samples = duration * pipeline._embedding.sample_rate
            min_num_frames = math.ceil(num_frames * min_num_samples / num_samples)
            clean_data = data * (1.0 * (np.sum(data, axis=2, keepdims=True) < 2))
        else:
            min_num_frames = -1
            clean_data = data

        chunks_per_batch = max(1, pipeline.embedding_batch_size // max(num_speakers, 1))
        batch_count = math.ceil(num_chunks / chunks_per_batch)
        device = pipeline._embedding.device
        if hook is not None:
            hook("embeddings", None, total=batch_count, completed=0)

        sliding_window = binary_segmentations.sliding_window
        embedding_batches = []
        for i, start in enumerate(range(0, num_chunks, chunks_per_batch), 1):
            stop = min(start + chunks_per_batch, num_chunks)
            waveforms, masks = [], []
            for c in range(start, stop):
                waveform, _ = pipeline._audio.crop(file, sliding_window[c], mode="pad")
                waveforms.append(waveform[None])
                chunk_masks = np.nan_to_num(data[c], nan=0.0).astype(np.float32)
                clean_masks = np.nan_to_num(clean_data[c], nan=0.0).astype(np.float32)
                for mask, clean_mask in zip(chunk_masks.T, clean_masks.T, strict=True):
                    used = clean_mask if np.sum(clean_mask) > min_num_frames else mask
                    masks.append(torch.from_numpy(used)[None])

            with torch.inference_mode():
                frames = model.forward_frames(torch.vstack(waveforms).to(device))
                frames = frames.repeat_interleave(num_speakers, dim=0)
                embedding_batch = model.forward_embedding(
                    frames, weights=torch.vstack(masks).to(device)
                )
            embedding_batch = embedding_batch.cpu().numpy()
            embedding_batches.append(embedding_batch)
            if hook is not None:
                hook("embeddings", embedding_batch, total=batch_count, completed=i)

        return np.vstack(embedding_batches).reshape(num_chunks, num_speakers, -1)

    return get_embeddings


# Loaded pipelines by model id. Batch runs and the API diarize many files in one
# process; reloading pyannote from disk for each short call adds seconds per file.
_PIPELINES: dict[str, object] = {}


def _load_pipeline(settings: Settings, progress: ProgressFn | None):
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
    from pyannote.audio import Pipeline as DiarizationPipeline

    # A downloaded pipeline loads from disk: no token and no network needed.
    # The token is only for the first download of the gated model.
    local = local_repo_snapshot(settings.diarization_model)
    pipeline = None
    if local is not None:
        log(progress, "Loading diarization model (local copy)…")
        try:
            pipeline = DiarizationPipeline.from_pretrained(local)
        except Exception as exc:
            if not settings.hf_token:
                raise
            log(progress, f"Local diarization model incomplete ({exc}); downloading…")
    if pipeline is None:
        if not settings.hf_token:
            raise RuntimeError(
                "A HuggingFace token is required to download the diarization model "
                "once. Set HF_TOKEN in your environment/.env and accept the model "
                f"terms at https://huggingface.co/{settings.diarization_model}"
            )
        log(progress, "Downloading diarization model…")
        try:
            pipeline = DiarizationPipeline.from_pretrained(
                settings.diarization_model, token=settings.hf_token
            )
        except HfHubHTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if not isinstance(exc, GatedRepoError) and status not in (401, 403):
                raise
            raise RuntimeError(
                f"Speaker model access denied. Accept the model terms at "
                f"https://huggingface.co/{settings.diarization_model} and provide a read token "
                "from that account in Settings or HF_TOKEN. To transcribe without speaker "
                "labels, turn off Identify speakers and retry."
            ) from None
    if hasattr(pipeline, "get_embeddings") and hasattr(pipeline, "_embedding"):
        pipeline.get_embeddings = _shared_trunk_get_embeddings(pipeline, pipeline.get_embeddings)
    return pipeline


_pipeline_lock = threading.Lock()


def diarize(
    wav_path: Path,
    settings: Settings,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
):
    # The shared pyannote pipeline changes device and state during inference.
    from speaker_transcribe.catalog import SPEECH_REPOS

    with _pipeline_lock:
        if settings.diarization_model == SPEECH_REPOS["nemotron"]:
            from speaker_transcribe.engines.speech import SpeechWorker

            key = (settings.diarization_model, settings.diarization_device)
            if key not in _PIPELINES:
                _PIPELINES.clear()
                log(progress, "Loading Nemotron 3 Diarization…")
                _PIPELINES[key] = SpeechWorker("nemotron", settings.diarization_device, on_progress)
            turns = _PIPELINES[key].request(wav_path)
            segments = [
                {"start": r["Start"], "end": r["End"], "speaker": r["Speaker"]} for r in turns
            ]
            speakers = {r["Speaker"]: f"Speaker {r['Speaker'] + 1}" for r in turns}
            log(progress, f"Diarization done — {len(speakers)} speaker(s) found.")
            return segments, speakers
        return _diarize(wav_path, settings, progress, on_progress)


def _diarize(
    wav_path: Path,
    settings: Settings,
    progress: ProgressFn | None,
    on_progress: ProgressBarFn | None = None,
):
    """Run pyannote diarization, returning (segments, speaker_map)."""
    import torch

    pipeline = _PIPELINES.get(settings.diarization_model)
    if pipeline is None:
        pipeline = _load_pipeline(settings, progress)
        _PIPELINES.clear()  # keep one pipeline, like the ASR model cache
        _PIPELINES[settings.diarization_model] = pipeline
    hook = _make_diarization_hook(progress, on_progress)
    # The pipeline crops overlapping windows repeatedly for speaker embeddings.
    # A waveform lets pyannote slice memory instead of reopening/decoding the
    # same prepared WAV thousands of times. All preparation already guarantees
    # mono 16 kHz PCM16, so the samples match its file decoder.
    audio = {
        "waveform": torch.from_numpy(read_wav_samples(wav_path)).unsqueeze(0),
        "sample_rate": 16000,
    }

    def run_on(device: str):
        pipeline.to(torch.device(device))
        return pipeline(
            audio,
            min_speakers=settings.min_speakers,
            max_speakers=settings.max_speakers,
            hook=hook,
        )

    device = settings.diarization_device or "cpu"
    log(progress, f"Diarizing on {device} (detecting speakers)…")
    try:
        output = run_on(device)
    except Exception as exc:
        if device == "cpu":
            raise
        log(progress, f"{device} diarization failed ({exc}); retrying on CPU…")
        output = run_on("cpu")

    segments: list[dict] = []
    if hasattr(output, "speaker_diarization"):
        for turn, speaker in output.speaker_diarization:
            segments.append({"start": turn.start, "end": turn.end, "speaker": speaker})
    elif hasattr(output, "itertracks"):
        for turn, _, speaker in output.itertracks(yield_label=True):
            segments.append({"start": turn.start, "end": turn.end, "speaker": speaker})
    else:
        raise RuntimeError("Unknown pyannote output format.")

    unique = sorted({s["speaker"] for s in segments})
    speaker_map = {spk: f"Speaker {i + 1}" for i, spk in enumerate(unique)}
    log(progress, f"Diarization done — {len(unique)} speaker(s) found.")
    return segments, speaker_map

"""Local speech models in a reusable process isolated from Transformers 4."""

import json
import os
import subprocess
import weakref
from pathlib import Path

from speaker_transcribe import speech_env
from speaker_transcribe.audio import wav_duration
from speaker_transcribe.catalog import SPEECH_REPOS
from speaker_transcribe.chunking import frame_energy, quiet_spans
from speaker_transcribe.engines.common import cached_model, log
from speaker_transcribe.hub import ensure_repo_downloaded, local_repo_snapshot
from speaker_transcribe.model_downloads import model_repos
from speaker_transcribe.transcript import emit_segment


def _stop(process):
    process.stdin.close()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    process.stdout.close()


class SpeechWorker:
    def __init__(self, kind, device, on_progress=None):
        if not speech_env.ready():
            raise RuntimeError("Run python -m speaker_transcribe.speech_env")
        repo = SPEECH_REPOS[kind]
        ensure_repo_downloaded(repo, on_progress, model_repos(kind, repo)[0][1])
        folder = local_repo_snapshot(repo, "model.safetensors")
        if not folder:
            raise RuntimeError(f"Incomplete snapshot: {repo}")
        self.proc = subprocess.Popen(
            [
                str(speech_env.PYTHON),
                "-I",
                str(Path(__file__).with_name("speech_worker.py")),
                kind,
                str(folder),
                device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=dict(os.environ, HF_HUB_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="1"),
        )
        self.close = weakref.finalize(self, _stop, self.proc)

    def request(self, path, **params):
        self.proc.stdin.write(json.dumps({"path": str(path), **params}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Speech worker stopped ({self.proc.poll()})")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]


def turn_windows(spans, diar):
    """Split at known speaker changes, avoiding tiny fragments at window edges."""
    changes = iter(
        turn["start"]
        for prev, turn in zip(diar, diar[1:], strict=False)
        if prev["speaker"] != turn["speaker"]
    )
    cut = next(changes, None)
    for start, end in spans:
        while cut is not None and cut < end:
            if min(cut - start, end - cut) >= 0.5:
                yield start, cut
                start = cut
            cut = next(changes, None)
        yield start, end


def transcribe(wav_path, settings, diar, sp_map, progress, on_progress=None):
    kind = settings.engine
    if kind == "canary" and not settings.language:
        raise ValueError("Canary requires a source language")
    log(progress, f"Loading {SPEECH_REPOS[kind]} ({settings.device})…")
    worker = cached_model(
        (kind, settings.device), lambda: SpeechWorker(kind, settings.device, on_progress)
    )
    duration = wav_duration(wav_path)
    if not duration:
        return
    # Short pause-bounded windows limit decoder memory and timestamp uncertainty.
    spans = quiet_spans(frame_energy(wav_path), duration, shortest=9, longest=15)
    for start, end in turn_windows(spans, diar):
        text = worker.request(
            wav_path,
            start=start,
            frames=round(end * 16000) - round(start * 16000),
            language=settings.language,
            target=settings.translation_target,
        )
        segment = emit_segment(start, end, text, diar, sp_map)
        if segment:
            yield segment
        if on_progress:
            on_progress("Transcribing", end / duration, None)

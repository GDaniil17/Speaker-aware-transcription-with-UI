"""A/B pyannote's speaker-embedding stage against the shared-trunk version.

Runs the full pyannote diarization pipeline on one prepared mono PCM16 16 kHz
WAV, alternating the original ``get_embeddings`` and the application's
shared-trunk replacement, and compares embeddings and the final speaker turns
against the first original run. Weights must already be cached locally.
Example: HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_embeddings.py \
    --wav out/input.wav --device mps --output out/embeddings.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from pyannote.audio import Pipeline

from speaker_transcribe.audio import read_wav_samples
from speaker_transcribe.catalog import DIARIZATION_MODEL
from speaker_transcribe.diarization import _shared_trunk_get_embeddings
from speaker_transcribe.hub import local_repo_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--order", default="orig,shared,orig,shared")
    parser.add_argument("--min-speakers", type=int, default=2)
    parser.add_argument("--max-speakers", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    local = local_repo_snapshot(DIARIZATION_MODEL)
    if local is None:
        raise SystemExit(f"{DIARIZATION_MODEL} is not cached locally.")
    pipeline = Pipeline.from_pretrained(local)
    pipeline.to(torch.device(args.device))
    variants = {
        "orig": pipeline.get_embeddings,
        "shared": _shared_trunk_get_embeddings(pipeline, pipeline.get_embeddings),
    }
    samples = torch.from_numpy(read_wav_samples(args.wav)).unsqueeze(0)
    audio = {"waveform": samples, "sample_rate": 16000}

    captured: dict = {}

    def hook(name, artifact=None, file=None, completed=None, total=None):
        if name != "embeddings":
            return
        if completed is None and artifact is not None:
            captured["embeddings"] = artifact
        elif completed == 0:
            captured["start"] = time.perf_counter()
        elif completed == total:
            captured["stop"] = time.perf_counter()

    runs: dict[str, list[dict]] = {}
    for variant in args.order.split(","):
        pipeline.get_embeddings = variants[variant]
        captured.clear()
        started = time.perf_counter()
        output = pipeline(
            audio, min_speakers=args.min_speakers, max_speakers=args.max_speakers, hook=hook
        )
        total = time.perf_counter() - started
        turns = [
            (turn.start, turn.end, speaker)
            for turn, _, speaker in output.speaker_diarization.itertracks(yield_label=True)
        ]
        runs.setdefault(variant, []).append(
            {
                "total_s": total,
                "embeddings_s": captured["stop"] - captured["start"],
                "turns": turns,
                "embeddings": captured["embeddings"],
            }
        )
        print(f"{variant}: total {total:.2f}s, embeddings {runs[variant][-1]['embeddings_s']:.2f}s")

    reference = runs["orig"][0]
    summary = {"wav": str(args.wav), "device": args.device, "runs": {}}
    for variant, results in runs.items():
        summary["runs"][variant] = [
            {
                "total_s": r["total_s"],
                "embeddings_s": r["embeddings_s"],
                "num_turns": len(r["turns"]),
                "same_turns_as_first_orig": r["turns"] == reference["turns"],
                "same_nan_positions": bool(
                    (np.isnan(r["embeddings"]) == np.isnan(reference["embeddings"])).all()
                ),
                "max_abs_embedding_diff": float(
                    np.nanmax(np.abs(r["embeddings"] - reference["embeddings"]))
                ),
            }
            for r in results
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

# GigaAM v4 offline performance

**Latest follow-up:** bounded parallel CPU decoding reduced the same full run from
**5:19.0 to 4:23.8 (1.21×)**, with **2.49× faster ASR** and all 1,029 final segments
unchanged. The cumulative improvement over the original 9:26.8 baseline is
**2.15× overall**. See [CPU scheduling measurements](cpu-optimization-options.md)
for the implementation, additional memory usage and Whisper results. A further
speaker-embedding change brought the run to **2:16.2**, and overlapping diarization
with ASR to **1:32.8 (about 6× cumulative)**; see
[speaker embedding measurements](speaker-embedding-performance.md). The sections
below describe the first optimization pass.

Measured on 29 November 2026. The optimized file-transcription pipeline processed the same **86-minute 36-second recording in 5:19.0 instead of 9:26.8**, reducing elapsed time by **43.7%** (**1.78× faster overall**) and saving **4:07.8**. GigaAM decoding was **3.55× faster**, and speaker embeddings were **1.08× faster**. All **1,029 final segments matched exactly**, including text, speaker labels, and start/end timestamps.

## Full recording results

| Stage | Before | After | Time reduction | Speedup |
| --- | ---: | ---: | ---: | ---: |
| GigaAM RNN-T decoding | 5:21.8 | 1:30.7 | 71.8% | 3.55× |
| Speaker embeddings | 3:32.8 | 3:17.0 | 7.4% | 1.08× |
| Segmentation | 0:11.9 | 0:11.9 | ≈0% | ≈1.00× |
| **Full pipeline** | **9:26.8** | **5:19.0** | **43.7%** | **1.78×** |

Both runs detected **943 speech pieces**. Model/VAD initialization, audio preparation and worker startup are included in the full-pipeline time. Decoding times exclude model loading and VAD, consistently for both versions. Overall throughput increased from approximately **9.2× to 16.3× real time**.

Hardware and settings: Apple M4 Pro, 12 CPU cores, 24 GiB unified memory, macOS 15.7.4; Python 3.12.7, torch 2.12.1, torchaudio 2.11.0, pyannote.audio 4.0.4, and the project's pinned GigaAM revision. GigaAM used CPU FP32; diarization used MPS with its existing CPU FFT fallback and embedding batch size 32. Audio preparation, model, language (`ru`), speaker limits (2–5), and watchdog settings (600 seconds) were held constant. Runs were sequential, used locally cached weights, and started in fresh processes.

The baseline is commit `aa312a9`, saved as a separate source snapshot before editing. This matched A/B benchmark is the basis of the table, rather than the earlier UI total of 9:42. With the project default speaker range, **both benchmark runs found three speakers**; the earlier UI log reported two. Speaker limits and diarization algorithms were not changed to force a different result.

## Changes implemented

- **Read prepared audio once and decode in memory.** GigaAM no longer writes a WAV and starts FFmpeg for every speech piece. Initial container decoding/resampling still happens once through the existing audio preparation code.
- **Decode only the E2E head.** The old SDK file API computed both E2E and raw text; the app kept only E2E. The new adapter uses the same pinned SDK forward/head helpers and timestamp calculation, without the unused raw decoding.
- **Use one PyTorch CPU thread for GigaAM on Apple Silicon.** The previous setting was eight on this Mac. The previous thread count is restored on completion, cancellation or failure. CUDA and other CPU platforms retain their existing thread settings.
- **Keep one prepared waveform for pyannote.** Its overlapping embedding windows now slice memory instead of creating a file decoder for every crop. Embedding batch size, FFT implementation, weights and clustering settings are unchanged.
- **Normalize PCM in place.** This removes one full-length temporary float32 allocation, about 333 MB for this recording, while preserving the exact PCM16-to-float32 values.

The tensor adapter calls private helpers from the pinned GigaAM revision. When upgrading that dependency, rerun output-equivalence checks as well as unit tests.

## Output checks

The full recording produced **1,029 segments before and after**. Every complete segment dictionary compared equal: text, speaker, start and end. This confirms no output change on this recording; it does not measure transcription accuracy against a human reference.

`make check` passed **109 tests**, with one existing test skipped.

A regression test covers the one-sample time-to-frame rounding used by the previous WAV slicing path. Other tests cover E2E-only selection, sample normalization, word timestamp offsets, restoring thread settings after failure, and reusing the same waveform through MPS-to-CPU diarization fallback.

## Repeated short tests

A separate 60-second Russian clip was used for three timed runs of each version, alternating order after model warmup. Times below are medians of the speech-decoding stage, excluding loading and VAD.

| Model | Before, seconds | After, seconds | Speedup |
| --- | ---: | ---: | ---: |
| gigaam-v4-rnnt | 3.054 | 1.122 | 2.72× |
| gigaam-v4-ctc | 2.737 | 0.996 | 2.75× |

All runs preserved the complete segment output and the captured word timestamps exactly: 112 words for RNN-T and 120 for CTC on this clip.

On the same tuning clip, a batch of four pieces with one CPU thread took **2.09 s**, compared with **1.26 s** for one piece at a time. Batching was therefore not enabled as the CPU default. These were exploratory timings; the repeated medians above and full-recording results are the validation measurements.

## Speaker embedding experiments

A 120-second excerpt of the full recording was used to isolate `get_embeddings`, reusing one fixed segmentation result and model. At batch size 32 and eight CPU threads, median time was **4.589 s from the file versus 4.116 s from memory**, a **10.3% reduction**. All embedding values, including NaN locations, matched exactly. The full pipeline showed a smaller **7.4% embedding-stage reduction**.

CPU thread counts 1, 2 and 4, and batch sizes 8, 16 and 64, were also tested. They did not improve on the retained configuration. Changing batch size introduced small numerical differences (maximum absolute embedding difference about 0.000002), so those variants were not adopted. In particular, GigaAM's one-thread result should not be applied globally to the diarization pipeline.

## Memory and measurement scope

The optimized full run's sampled peak sum of process RSS was **2,758 MiB** across the parent and its children. Shared pages can be counted twice, and this is not a VRAM or physical-memory measurement. Baseline peak memory is unavailable because the first benchmark runner had a metadata-export error after inference and transcript export completed. Its complete stage log preserved baseline timings at millisecond resolution; those timings and saved output were recovered. No measured memory-reduction percentage is claimed.

Holding the waveform adds a full-length float32 array during the relevant processing stages. In-place normalization removes a duplicate temporary array, but that alone does not establish a lower overall peak memory requirement.

There is one complete long-recording run per version, supplemented by the repeated short tests. The full-run comparison includes startup, loading, VAD, diarization and ASR, ending at pipeline completion; benchmark JSON/text export is outside that interval. Results apply to this Mac and these inputs. CUDA, ONNX, native GigaAM MPS inference, concurrent clients, and other ASR families were not performance-tested in this change.

## Reproduction

Use the existing project virtual environment and cached models. The benchmark script saves stage timings, segments, transcript text and optional process-tree memory samples. It does not silently skip failed chunks. Run versions sequentially with the same input and settings.

```bash
# Baseline source, using the same interpreter and dependencies:
git worktree add /tmp/transcribe-before aa312a9
PYTHONPATH=/tmp/transcribe-before/src .venv/bin/python scripts/benchmark_transcription.py \
  --input /path/to/recording.mov --out-dir out/performance/before \
  --min-speakers 2 --max-speakers 5

# Optimized source:
PYTHONPATH="$PWD/src" .venv/bin/python scripts/benchmark_transcription.py \
  --input /path/to/recording.mov --out-dir out/performance/after \
  --min-speakers 2 --max-speakers 5
```

Windows uses `.venv\Scripts\python.exe` and its shell's environment-variable syntax. Public models can be downloaded beforehand; the measured runs used `HF_HUB_OFFLINE=1` to avoid network variability.

Local measurement artifacts: `out/performance/report.json`, `full-comparison.json`, `micro.json`, `embedding-explore.json`, and the `before-full` / `after-full` directories. Recordings and transcript artifacts are ignored by Git.

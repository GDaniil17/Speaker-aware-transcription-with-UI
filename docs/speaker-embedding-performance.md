# Speaker embeddings: one trunk pass per chunk, then overlap with ASR

Measured on 29 November 2026, after commit `0a63165`, on the same Apple M4 Pro (12 CPU cores, 24 GiB memory) as the [first optimization report](gigaam-v4-performance.md) and the [CPU scheduling measurements](cpu-optimization-options.md). Both changes are enabled in the application. The second, [running diarization alongside transcription](#diarizing-while-transcribing), brought the same run to **1:33–1:36**.

## Result

The same 86:36 recording and settings went from **4:23.8 to 2:16.2 (1.94× faster overall, 48.4% less time)**. All **1,029 final segments matched exactly**: text, speaker labels and start/end times. Three speakers were found, as before.

| Stage | Previous | Shared trunk | Speedup |
| --- | ---: | ---: | ---: |
| Speaker embeddings (MPS) | 196.872 s | 70.962 s | **2.77×** |
| Segmentation | 11.930 s | 11.967 s | ≈1.00× |
| GigaAM v4 RNN-T ASR (CPU) | 36.364 s | 35.161 s | ≈1.03× (unchanged code) |
| **Full pipeline** | **263.797 s** | **136.177 s** | **1.94×** |

Relative to the original 566.808-second baseline, the cumulative speedup is **4.16×**. The sampled peak sum of process RSS was 4,590 MiB, against 4,672 MiB previously; no memory-reduction claim is made.

## What changed

pyannote's `community-1` pipeline extracts one embedding per (10-second chunk, local speaker) pair. With a 1-second step and three local speakers, it passed every chunk's waveform through fbank extraction and the WeSpeaker ResNet34 trunk **three times**. Only the final statistics pooling depends on the speaker mask; the fbank and convolutional trunk are identical for all speakers of a chunk.

`diarization._shared_trunk_get_embeddings` replaces `get_embeddings` on the loaded pipeline. It computes `forward_frames` once per chunk, repeats the frame features for each local speaker and calls `forward_embedding` with each speaker's mask. Mask selection (NaN handling, the exclude-overlap fallback to the full mask when too few clean frames remain), pooling, weights, clustering and all settings are pyannote's own. Embedding models without `forward_frames`/`forward_embedding`, and pyannote's training mode, fall back to the original method.

Each trunk batch holds `embedding_batch_size // local_speakers` chunks (32 // 3 = 10), so the pooled batches stay close to the previous 32 embeddings.

## Output checks

- **Full recording, production path** (`run_pipeline`, MPS diarization): 1,029/1,029 segment dictionaries equal to the previous saved run.
- **10-minute excerpt, MPS, two alternating runs each**: identical speaker turns (164), identical NaN positions; maximum absolute embedding difference **2.4 × 10⁻⁶**. Repeated original runs differed by exactly 0.
- **10-minute excerpt, CPU, one run each**: identical speaker turns; maximum difference **3.8 × 10⁻⁶**.

The small embedding differences come from different batch composition in the convolution kernels (the earlier report saw the same magnitude when only the batch size changed). They are float rounding, not a different computation, and did not change clustering on these inputs. Exact embedding bit-equality is therefore **not** claimed; equality of the final segments is what was verified. A unit test compares the shared path with pyannote's own `SpeakerDiarization.get_embeddings` on a real (randomly initialized) WeSpeaker ResNet34, with and without overlap exclusion, inactive speakers and NaN masks.

## Repeated excerpt timings

| Device / input | Original embeddings | Shared trunk | Speedup |
| --- | ---: | ---: | ---: |
| MPS / 600 s | 22.814, 22.332 s | 7.878, 8.070 s | **2.83×** (mean of two) |
| CPU / 600 s | 333.368 s | 59.211 s | **5.63×** |

On CPU the gain exceeds the 3× reduction in trunk passes, presumably because fbank extraction (`torch.vmap` over the batch) is also tripled in the original path and is relatively more expensive there; this was not profiled separately. CPU diarization remains much slower than MPS on this Mac.

## Measurement scope

The full-run input was the previously prepared 16 kHz WAV of the same recording; re-preparing it produced bit-identical samples, and the previous run's segments were reproduced exactly. One complete long run of the new version is compared against the saved previous run; the 10-minute excerpts provide repeated A/B timings. Results apply to this Mac and pyannote.audio 4.0.4. The replacement reads private pyannote attributes (`_embedding`, `_audio`), so rerun the equivalence checks when upgrading pyannote.

## Reproduce

```bash
HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_embeddings.py \
  --wav /path/to/prepared.wav --device mps --output out/embeddings-mps.json

HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_transcription.py \
  --input /path/to/recording.mov --gigaam-workers 0 \
  --min-speakers 2 --max-speakers 5 --out-dir out/shared-full
```

Local evidence (ignored by Git): `out/emb-research/mps-10min.json`, `cpu-10min.json`, `full-comparison.json` and `shared-full/`.

## Diarizing while transcribing

After the embedding change, the run was still strictly sequential: about 83 s of diarization (MPS), then 49 s of GigaAM (14 s model loading plus 35 s CPU decoding). ASR waited only because engines attributed speakers while emitting segments. Speaker attribution is a pure function of the ASR output (times, text, word timestamps) and the diarization turns, so it can run later without changing its result.

**Implementation.** When enabled, diarization runs in a background thread of the parent process, and transcription runs as before in the killable worker process. Engines receive a `DeferredDiarization` marker. `speaker_for`, `emit_segment` and `split_by_speaker` then keep the segment times, the unstripped text and the word timestamps instead of attributing. Once all audio is transcribed, the pipeline waits for diarization and calls the same functions on the kept data. For chunked retries this happens in each chunk's own timeline, against the same shifted turns the engine would have received, followed by the same offset addition. The result is therefore the same computation as before, only performed later, and needs no separate tolerance.

- **When it is enabled.** `--parallel-diarization auto|on|off` (`Settings.parallel_diarization`). `auto` enables it only when diarization runs on MPS/CUDA and ASR on the CPU (GigaAM, SenseVoice, Parakeet ONNX, CPU faster-whisper), because only that combination was measured. MLX Whisper/Parakeet would share the GPU with diarization, and an all-CPU run would compete for cores, so both stay sequential unless set to `on`.
- **Isolation.** It also requires the worker process (`stall_timeout > 0`). GigaAM changes PyTorch's process-wide thread count, so the two stages must not share a process.
- **Errors.** A diarization error, including after its own MPS-to-CPU retry, is raised once transcription finishes. A transcription error stops diarization at its next progress callback and is then raised.
- **Progress.** The progress bar follows transcription while it runs, then diarization. Log lines from both stages arrive as they happen, so the UI's per-step durations show time until the next message, not per-stage compute time.

| Run (same 86:36 recording, MPS diarization, GigaAM v4 RNN-T on CPU) | Sequential | Parallel |
| --- | ---: | ---: |
| First pair | 136.177 s | 92.791 s |
| Second pair, run back to back | 138.837 s | 95.511 s |
| **Speedup** | | **1.47× / 1.45×** |

All four runs produced the same **1,029 segments**, equal to the saved run from before both changes (text, speakers and start/end). The stages slow each other a little: embeddings took 75.5/77.3 s instead of 70.3/71.0 s, and GigaAM decoding 43.4/45.7 s instead of 35.2/37.8 s. Diarization finishes last, so the run now ends 1.5–1.6 s after diarization does. Relative to the original 566.808 s baseline, the cumulative speedup is about **6×** (5.9–6.1×).

The sampled peak sum of process RSS was 3,978/4,658 MiB in parallel runs against 3,794/4,590 MiB in sequential runs. Both models are loaded at the same time, but the sampled peaks overlap too much to quantify the extra memory.

Local evidence (ignored by Git): `out/emb-research/parallel-full/`, `repeat-off/`, `repeat-on/`.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_transcription.py \
  --input /path/to/recording.mov --parallel-diarization off --out-dir out/sequential
HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_transcription.py \
  --input /path/to/recording.mov --parallel-diarization on --out-dir out/parallel
```

## Remaining candidates

Diarization now bounds the run: about 11 s of segmentation and 75 s of embeddings on MPS. The parallel mode was not measured with all-CPU diarization, MLX ASR or CUDA. Caching per-stage results would remove repeated work when the same recording is processed again, but would not speed up the first run.

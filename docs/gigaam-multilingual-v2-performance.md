# GigaAM Multilingual-v2 against the v4 baseline

Measured on 8 December 2026. `gigaam-multilingual-v2-rnnt` runs through the same
optimized path as v4 ([v4 measurements](gigaam-v4-performance.md),
[CPU scheduling](cpu-optimization-options.md)): audio decoded once in memory, only
the E2E head decoded, one PyTorch thread per speech piece, and up to eight pieces in
parallel on Apple CPUs. The baseline is `gigaam-v4-rnnt` with identical settings.

**Result:** on a 10-minute Russian recording, Multilingual-v2 transcribes at about
**59× real time against 130× for v4 (2.2× slower)** on the CPU. On the Apple GPU it
reaches **93–102×, 1.7× faster than its CPU path, with identical output**; the app
uses the GPU automatically when diarization is not using it (see below). Output
repeated exactly in every run. Choose v4 for Russian and English; choose Multilingual-v2 for the other 19
languages it supports.

## Speeding it up: the Apple GPU

Profiling one-thread decoding showed the encoder takes **92%** of the time (764M of
775M parameters); the RNN-T head takes 7%. So only a faster encoder helps.

**Reduced precision on the CPU does not help on Apple Silicon.** FP32 matrix products
go through Apple's matrix units: a 200×1024 by 1024×4096 product took 1.2 ms on one
thread, against 13.9 ms with int8 dynamic quantization (QNNPACK, the only engine in
this build), 22 ms in FP16 and 38 ms in BF16. FP16 on the GPU overflows in the
encoder (`value cannot be converted to type c10::Half without overflow`).

**FP32 on the Apple GPU (MPS) does help, with no quality cost.** The encoder runs on
the GPU in batches of eight pieces of similar length; the RNN-T head stays on the
CPU, where its per-token steps are cheaper. Every measured output was identical to
CPU decoding, segment for segment, including word timestamps.

ASR only, `language=ru`, warm, times include reading audio and Silero VAD (1.3 s on
the 10-minute clip):

| Recording | CPU, 8 workers | Apple GPU | Speedup | Output |
| --- | ---: | ---: | ---: | --- |
| 10 min, Multilingual-v2 | 10.1 s (59×) | 5.9 s (102×) | 1.7× | identical |
| 86 min 37 s, Multilingual-v2 | 90.0 / 93.7 s (56–58×) | 51.8 / 55.7 s (93–100×) | 1.7× | identical, 912 segments |
| 10 min, v4 (baseline model) | 4.6 s (130×) | 3.3 s (182×) | 1.4× | identical |

Encoder batch size on the 10-minute clip, globally length-sorted (excluding VAD):
1 → 7.9 s, **8 → 4.8 s**, 16 → 5.5 s, 32 → 6.1 s. Production sorts within windows of
128 pieces so that results still arrive in order on long recordings; windows of 32
and 64 were slower (7.6 s and 6.3 s), 128 matched a global sort (5.9 s).

### With speaker diarization

Pyannote diarization also uses the GPU, and the app already overlaps CPU ASR with GPU
diarization. Full pipeline on the 10-minute clip, fresh process per run, Multilingual-v2:

| Configuration | Runs, s | Median |
| --- | --- | ---: |
| A. CPU ASR, overlapped with GPU diarization (default) | 18.7, 19.5, 18.3, 19.1, 18.9 | 18.9 s |
| B. GPU ASR, overlapped with GPU diarization | **33.9**, 17.2, 16.8, 16.6, 16.8 | 16.8 s warm |
| C. GPU ASR after GPU diarization | 29.0, 25.1 | 27.1 s |

All 12 runs produced identical transcripts and speakers. Sharing the GPU (B) was
11% faster once warm, but the first run in a cold state took 33.9 s, 1.8× slower
than A (Metal compiles and caches its kernels). C loses because model loading is no
longer hidden behind diarization.

**Policy (`--gigaam-device auto`, the default):** on Apple Silicon, use the GPU when
diarization is off or runs on the CPU; keep ASR on the CPU when diarization uses the
GPU. `--gigaam-device mps` opts in to configuration B; `cpu` forces the CPU. CUDA is
unchanged. The policy covers v4 too, whose output was also identical on the GPU.

## Speed on the CPU

ASR only (no diarization), CPU FP32, the default worker policy (8 workers),
`out/cpu-research/sample-10min.wav` (600 s, Russian, 16 kHz mono). Three rounds in
alternating order; model loading and a 4-second warmup are excluded. Times include
reading audio, Silero VAD and decoding.

| Model | Language | Median, s | Runs, s | × real time |
| --- | --- | ---: | --- | ---: |
| `gigaam-v4-rnnt` (baseline) | `ru` | 4.598 | 4.596–4.639 | 130.5 |
| `gigaam-multilingual-v2-rnnt` | `ru` | 10.111 | 9.847–10.277 | 59.3 |
| `gigaam-multilingual-v2-rnnt` | auto | 9.998 | 9.981–10.268 | 60.0 |

Automatic language detection costs nothing measurable: the language is a learned
conditioning vector, not an extra decoding pass. The checkpoint is 1.57 GB
against 0.49 GB for v4 RNN-T. Loading it from a warm disk cache took about 4–5 s.
The benchmark process peaked at about 5.4 GB RSS with both models loaded in turn;
the memory of a single model was not measured separately.

## Does the v4 scheduling suit the larger model?

The same clip with `language=ru`, one run per setting (8 repeated at the end):

| Workers | Seconds | × real time |
| ---: | ---: | ---: |
| 1 | 32.835 | 18.3 |
| 4 | 14.716 | 40.8 |
| 8 (default) | 10.232 / 10.227 | 58.6 |
| 12 | 9.879 | 60.7 |

Parallel pieces help as much as they do for v4: eight workers are **3.2× faster than
serial**. Twelve workers were about 3% faster in a single run, which is close to
the noise, so the default stays at eight (the M4 Pro's performance cores). Every
worker count produced the same output exactly.

## Output

Each model gave identical segments in all three rounds. There is no human reference
for this recording, so **no WER was computed**, and this does not show which model
is more accurate. Word agreement (matched words over the longer transcript):

| Pair | Agreement |
| --- | ---: |
| v4 vs Multilingual-v2 (`ru`) | 88.3% |
| v4 vs Multilingual-v2 (auto) | 87.4% |
| Multilingual-v2 `ru` vs auto | 94.9% |

Specifying the language changes the text slightly (5% of words) even on clearly
Russian speech, so set it when it is known. The upstream evaluation reports
Multilingual-v2 at 2.30% WER on Russian. Non-Russian audio was not tested here.

## Setup and reproduction

Apple M4 Pro (12 CPU cores), macOS 15.7.4, Python 3.12, torch 2.12.1, the pinned
GigaAM SDK revision `e9bbf2e`. The checkpoint's MD5 matched the SDK's expected
hash. Raw results in `out/gigaam-multilingual-v2/` (ignored by Git): `ab-10min.json`,
`mps.json`, `full-asr-cpu-mps.json` and the `pipeline/` runs.

```bash
# Worker sweep through the production engine (language fixed to ru):
.venv/bin/python scripts/benchmark_cpu_engines.py --engine gigaam \
  --model gigaam-multilingual-v2-rnnt --wav out/cpu-research/sample-10min.wav \
  --counts 8 1 4 12 --output out/gigaam-multilingual-v2/workers.json

# Full pipeline, GPU ASR overlapped with GPU diarization (configuration B):
.venv/bin/python scripts/benchmark_transcription.py --input recording.mov \
  --model gigaam-multilingual-v2-rnnt --gigaam-device mps --parallel-diarization on \
  --out-dir out/gigaam-multilingual-v2/pipeline/B

# Full pipeline with diarization, either model:
.venv/bin/python scripts/benchmark_transcription.py --input recording.mov \
  --model gigaam-multilingual-v2-rnnt --language ru --out-dir out/gigaam-multilingual-v2/full
```

# CPU scheduling optimizations and measurements

**Latest follow-up:** sharing the speaker-embedding trunk across local speakers cut the same full run from 4:23.8 to **2:16.2 (1.94×)**, and running diarization alongside ASR to **1:32.8**, with identical segments; see [speaker embedding measurements](speaker-embedding-performance.md).

Measured on 29 November 2026, after commit `cf28740`, on the same Apple M4 Pro (12 CPU cores, 24 GiB memory) as [the implemented optimization report](gigaam-v4-performance.md). The scheduling changes and Whisper window fix described below are now enabled in the application. The initial experiments and the later production-path validation are distinguished explicitly.

## Production-path validation

The implemented bounded scheduler was tested through `run_pipeline`, including preparation, MPS diarization, model loading, the child-process watchdog, progress and final speaker attribution. The same 86:36 recording and settings produced **1,029 exactly matching final segment dictionaries**, including text, speakers and start/end times; all 943 VAD pieces were processed. Both runs found three speakers with the same 2–5 speaker limits. This is one complete follow-up run, compared with the saved complete run from the first optimization pass.

| Stage | Previous implementation | Parallel implementation | Speedup |
| --- | ---: | ---: | ---: |
| GigaAM v4 RNN-T ASR | 90.689 s | 36.364 s | **2.49×** |
| Speaker embeddings | 196.989 s | 196.872 s | ≈1.00× |
| Full pipeline | 318.967 s (5:19.0) | 263.797 s (4:23.8) | **1.21×** |

This saves **55.170 seconds / 17.3%** over the previously optimized pipeline. Relative to the original 566.808-second baseline, the cumulative speedup is **2.15× overall**. The prototype's 2.73× decoding result below is not claimed as the measured production speedup: the production scheduler bounds queued work and includes ordered emission, speaker attribution and progress delivery in its ASR interval.

The sampled peak sum of process RSS increased from **2,758 to 4,672 MiB**. This includes the parent and child processes, can double-count shared pages and is not physical memory or VRAM usage. Parallel inference keeps more activations alive. On a memory-constrained machine, reduce `--gigaam-workers`; no memory-reduction claim is made.

`make check` passed **119 tests**, with one existing skip. New tests cover out-of-order task completion with ordered emission, bounded submission, shutdown on generator close or failure, thread restoration, Whisper CPU-count cache invalidation, CPU-core limits, CUDA defaults and clamping old 60-second settings to the encoder window.

Local full-run evidence: `out/performance/parallel-full/metrics.json`, `segments.json` and `out/performance/parallel-comparison.json`. The input, weights and transcript artifacts remain ignored by Git.

## Repeated production-engine checks

The production adapters were also tested with `scripts/benchmark_cpu_engines.py`. Baseline and auto settings alternated twice after warmup; the table reports medians. Model loading and the four-second warmup are excluded. GigaAM uses the same FP32 checkpoint, and Whisper uses the same locally converted checkpoint in INT8 for both settings. Unlike the initial in-memory probe, these adapter intervals include reading/decoding the WAV and VAD. No other benchmark ran concurrently.

| Engine / input | Baseline | Auto (8 workers/threads) | Speedup |
| --- | ---: | ---: | ---: |
| GigaAM v4 CTC / 600 s, 110 pieces | 11.700 s | 4.691 s | **2.49×** |
| Whisper large-v3-turbo INT8 / 120 s | 19.628 s | 15.593 s | **1.26×** |

All four runs per engine produced exactly matching final segment dictionaries (text, segment boundaries and speaker fields). These production-adapter checks do not separately capture GigaAM word timestamps or Whisper token IDs; the initial probes above/below provide their own more detailed equality checks. No full-recording Whisper speedup is claimed.

Raw run times: CTC serial 11.371/12.028 s, parallel 4.665/4.716 s; Whisper four threads 19.542/19.715 s, eight threads 15.710/15.477 s. The production Whisper result (**1.26×**) supersedes the initial single-eight-thread probe of 1.36–1.37× as the measured application-path improvement.

Local evidence: `out/cpu-research/production-ctc.json` and `production-whisper.json`.

Reproduce using the existing virtual environment and a prepared WAV:

```bash
HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_cpu_engines.py \
  --engine gigaam --model gigaam-v4-ctc --wav /path/to/prepared.wav \
  --seconds 600 --counts 1 0 1 0 --output out/ctc-cpu.json

HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_cpu_engines.py \
  --engine whisper --model /path/to/ctranslate2-model --wav /path/to/prepared.wav \
  --seconds 120 --counts 4 0 4 0 --output out/whisper-cpu.json

HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_transcription.py \
  --input /path/to/recording.mov --gigaam-workers 0 \
  --min-speakers 2 --max-speakers 5 --out-dir out/parallel-full
```

## GigaAM: parallel independent speech pieces

There is a further substantial gain without changing model weights, FP32 precision, VAD boundaries or decoding settings. The previous implementation used one PyTorch intra-op thread and processed pieces sequentially. The initial prototype used eight Python worker threads sharing the same loaded `v4_rnnt` model; each worker enters inference mode and decodes a different piece. Results are collected in original order. It does not load eight model copies.

Full input: the same 86:36 Ozon recording, with all 943 speech pieces. Audio preparation, VAD and model loading are outside these timings; the timed interval includes submitting and collecting all decoding work.

| Scheduling | Decoding time | Speedup against this experiment's sequential run |
| --- | ---: | ---: |
| 1 worker, 1 intra-op thread | 87.536 s | 1.00× |
| 8 workers, 1 intra-op thread each | 31.970 s | 2.74× |
| 8 workers, repeated | 32.085 s | 2.73× |

For both prototype parallel runs, **943/943 complete results matched exactly**: text and every word's start/end timestamp. This is output equivalence on this recording, not an accuracy score against a human transcript. The full downstream pipeline validation of the production scheduler is reported above.

On a separate 600-second excerpt (110 pieces), 1/2/4/8 workers took 11.203/7.198/4.965/3.790 seconds. Sequential repeats took 10.507 and 12.087 seconds; four-worker repeat took 5.177 seconds. All outputs matched. Length-sorted padded batches of four or eight pieces took 6.948/6.596 seconds with one intra-op thread: an improvement over sequential execution on this excerpt, but slower than independent workers.

Replacing the previous full-pipeline ASR stage (90.689 s) with approximately 32 s would change the earlier 318.967 s total to approximately **260 s (4:20), about 18% less time / 1.23× faster overall**. This is a projection, not a measured end-to-end run. The remaining approximately 197-second speaker-embedding stage would dominate. The earlier 1.78× overall improvement and this experiment's 2.73× ASR improvement must not be multiplied as overall speedups.

The subsequent production run measured **263.797 seconds**, as detailed above; it supersedes this initial projection.

The implemented scheduler bounds submitted-but-not-emitted pieces to twice the worker count, yields results/progress in input order, propagates failures and cancels queued work on error or generator close. Running work finishes before the previous PyTorch thread count is restored. A process-local lock serializes GigaAM runs while that global setting is changed. The default is up to eight performance cores on Apple CPU, capped by the number of pieces; other CPU platforms retain sequential execution unless explicitly configured, and CUDA stays sequential. Workers share one model. The existing subprocess watchdog still handles stalled inference. Independent concurrent jobs and additional activation memory need separate resource-budget testing.

Local prototype and raw results (ignored by Git): `.cache/cpu-research/bench_gigaam.py`, `bench_gigaam_full.py`; `out/cpu-research/gigaam-scheduling.json`, `gigaam-parallel-full.json`.

## Whisper: tune the existing CPU runtime

The application already uses faster-whisper/CTranslate2, INT8 on CPU, automatic beam size 1 and a batch-size default of 8. Enabling those again is not a new optimization. Previously the model constructor left `cpu_threads` at faster-whisper's default of 4. It now selects up to eight performance/physical cores on CPU. The count is included in the model cache key, so changing it rebuilds the model. CUDA retains its previous default. Thread scheduling and the numeric compute type should be measured separately.

The CPU experiment uses Whisper large-v3-turbo and the same 120 seconds from the 600-second excerpt, Russian language, beam size 1, temperature 0, VAD enabled and 30-second chunks. Loading and a four-second warmup are excluded; feature extraction, VAD and consumption of the complete segment generator are included. Every case uses the same waveform. This is a short exploratory benchmark, not a full-recording result.

To avoid downloading another large checkpoint, the already cached MLX large-v3-turbo learned weights were mapped to Hugging Face layout with strict state-dictionary checking, then converted using the official CTranslate2 WhisperLoader. Learned FP16 values were retained and expanded to FP32 storage; the fixed encoder positional table was regenerated. INT8 is runtime quantization of that same converted checkpoint. This compares CPU runtime settings against one another; it does not compare CPU output with MLX output or establish equivalence with every independently converted checkpoint.

| Precision | CPU threads | Batch size | Seconds |
| --- | ---: | ---: | ---: |
| float32 | 4 | 8 | 12.509 |
| float32 | 1 | 8 | 17.374 |
| float32 | 2 | 8 | 13.657 |
| float32 | 8 | 8 | 10.313 |
| float32 | 4 | 1 | 12.252 |
| float32 | 4 | 8 | 11.993 |
| int8 | 4 | 8 | 19.625 |
| int8 | 1 | 8 | 62.917 |
| int8 | 2 | 8 | 33.856 |
| int8 | 8 | 8 | 14.405 |
| int8 | 4 | 1 | 22.170 |
| int8 | 4 | 8 | 19.725 |

Changing only CPU threads from 4 to 8 improved FP32 from 11.993–12.509 s to 10.313 s (**1.16–1.21×**) and INT8 from 19.625–19.725 s to 14.405 s (**1.36–1.37×**). All configurations within each precision matched their reference exactly. Each eight-thread configuration has one timed run; default four-thread/batch-eight cases were repeated. These are tuning candidates, not robust full-recording speedup estimates.

On this Apple CPU, INT8 was slower than FP32 in these tests. In addition, the saved FP32 and INT8 transcripts **differed in text**. Precision is therefore a separate decision from thread scheduling. A different CPU or checkpoint can give different results.

The short excerpt produces only four output chunks, so batch size 8 has at most four populated entries. This cannot establish the best batch size for a long recording. Identical-output checks compare each runtime configuration against the first run of the same precision, including segment start/end, text and token IDs. Different precisions are not assumed to be output-equivalent.

Local scripts and results (ignored by Git): `.cache/cpu-research/convert_whisper.py`, `bench_whisper.py`; `out/cpu-research/whisper-conversion.json`, `whisper-cpu.json`.

## Whisper chunk length correctness fix

Previously the application defaulted to `chunk_length=60` and exposed 15–120 seconds in the UI. It now defaults to 30 seconds, the UI offers 15–30 seconds, and the batched engine clamps even older persisted settings to 1–30 seconds. In the installed faster-whisper **1.2.1 batched pipeline**, `chunk_length` can create VAD-merged chunks longer than 30 seconds, but each chunk's features are then passed through `pad_or_trim` with its default 3,000 frames, i.e. 30 seconds. The excess features are discarded. Explicit clips longer than 30 seconds even trigger a warning about this in the upstream source; the VAD-created chunk path does not emit that warning.

CPU Whisper benchmarks here use 30-second chunks throughout. A 60-second-vs-30-second speed comparison could reward discarded audio and is not a valid optimization result. Restricting this batched path to at most 30 seconds is a correctness fix, separate from speed tuning. This observation does not concern the separate MLX transcription path, which does not receive this setting.

A preprocessing audit of the same 120-second excerpt confirmed the exposure: with a 60-second limit, `collect_chunks` produced chunks of 59.264 and 52.736 seconds, so the later 30-second feature crop discards approximately **52 seconds of the 112 seconds of VAD-selected audio**. With a 30-second limit, chunks were 29.136, 26.320, 27.344 and 29.200 seconds, with no excess over the feature limit. This is a chunk/feature audit, not a word-accuracy comparison of two transcripts. Local evidence: `out/cpu-research/whisper-chunk-audit.json`.

Evidence: installed `faster_whisper/transcribe.py`, lines 394–449 and 466–516, and `faster_whisper/audio.py`, `pad_or_trim(length=3000)`; [versioned upstream implementation](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py).

## Other options, not measured here

- Cache per-stage results by input content, prepared-audio parameters, checkpoint version and inference settings. This can eliminate repeated ASR/diarization when revisiting a recording, but does not accelerate the first run. Cache invalidation and disk-space limits are required.
- Test GigaAM's ONNX execution and graph optimization using the same weights. Export/conversion alone does not establish a speedup or identical numeric output.
- Test independent Whisper chunk requests with CTranslate2 workers. Keep the product of worker count and intra-op threads within the CPU budget. The project's batched path already decodes chunks independently, but application scheduling, ordering and state must still be handled. More workers are not automatically faster.
- Quantization of GigaAM or changing Whisper precision can retain the model architecture and source checkpoint while changing arithmetic and potentially the transcript. Measure these separately from scheduling; do not claim exact output preservation in advance.

[CTranslate2's official performance guidance](https://opennmt.net/CTranslate2/performance.html) recommends testing inter-request parallelism for volume processing and avoiding more total threads than physical cores. Hardware matters: its Intel-specific recommendations do not establish results on this Apple CPU.

All experiments used the existing project `.venv`; no packages were installed into the system Python. Use `--gigaam-workers 1` for sequential GigaAM or `--gigaam-workers N` to override its auto selection. Use `--cpu-threads N` to override Whisper CPU threads. Both accept 0 for auto and are also available as `Settings.gigaam_workers` and `Settings.cpu_threads`. Changing Whisper precision was not adopted.

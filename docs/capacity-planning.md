# Capacity planning: how many GPU hours a call volume needs

## The target

| | |
| --- | --- |
| Daily volume | 45,500 min of audio = **758.3 h** |
| Calls per day | 9,100 (5.0 min on average) |
| Rate needed for one GPU to finish in 24 h | 758.3 h / 24 h = **31.6× real time**, without pauses |
| Rate needed to finish in an 8-hour night | **94.8× real time** |

"× real time" is audio seconds processed per wall-clock second, for the whole
pipeline: decoding the file, speaker identification (pyannote) and speech
recognition (GigaAM). Hours per day = 758.3 / rate. GPUs needed = hours / 24.

## Measured so far

On an Apple M4 Pro (no NVIDIA GPU), with GigaAM Multilingual-v2, Russian, speaker
identification on, and 5-minute MP3 calls cut from a real meeting recording:

| Configuration | Steady rate | Hours for 45,500 min | Output |
| --- | --- | --- | --- |
| 1 worker | 25.6× | 29.6 h | reference |
| 2 workers | 30.9× | 24.5 h | 6 of 6 files byte-identical |

The time per call split into 44% speaker identification, 54% speech recognition and
1% file decoding. The first call of each worker also loads the models, about 10 s
extra; "steady" excludes it.

**There is no T4 measurement yet.** A T4 runs both models on CUDA, so its rate can
be higher or lower than the Mac's. Measure it on your own calls before sizing (see
below): call length, silence and speaker count all change the rate.

## What keeps the GPU busy

`transcribe-batch` processes a folder with these settings:

- **Models stay loaded.** Each worker loads GigaAM and pyannote once, not once per
  file. For 9,100 short calls this matters: a reload costs seconds per file.
- **Several workers share the GPU** (`--workers N`). While one worker decodes a file
  or runs CPU work (VAD, clustering), another keeps the GPU busy. Every worker holds
  its own copy of the models: an estimated 2 GB of GPU memory (the benchmark reports
  the measured figure), so a 16 GB T4 has room for several. The useful limit is usually CPU cores: plan on at least 2 vCPUs per
  worker.
- **Batched speech recognition on the GPU** (`--gigaam-batch N`). Encodes N speech
  pieces per call instead of one. Measured faster on Apple GPUs, not yet on CUDA, so
  CUDA keeps 1 unless you set it. The benchmark compares the transcripts with the
  one-at-a-time run.
- **Longest files first** across a shared queue, so workers finish together.
- **Resume.** Finished files are skipped, so a stopped run continues where it left
  off. One bad file is logged and does not stop the run.

```bash
transcribe-batch --input-dir /data/calls/2026-12-09 --out-dir /data/transcripts/2026-12-09 \
  --workers 2 --gigaam-batch 16 --language ru --daily-minutes 45500
```

It writes `batch-summary.json` with the rate, the time split and the projected hours
per day.

## Measure the T4

In Colab (T4 runtime), after notebook steps 1–3, run the two cells in
`out/colab/t4-capacity-cells.py`:

1. **Cell A** uploads `out/colab/app-src.tar.gz`, which is this code until it is pushed.
2. **Cell B** runs the same random sample of your calls (default 24) with each
   configuration:
   - one piece at a time;
   - GPU batches of 8;
   - GPU batches of 16;
   - batches of 16 with 2 workers.

   It prints the rate, hours per day, T4s needed, GPU utilisation and memory, and
   word agreement with the first run. Then it names the fastest configuration with
   at least 98% agreement.

Colab's T4 runtime has only 2 vCPUs, so it underestimates multi-worker gains. A cloud
VM with 4–8 vCPUs per T4 (for example, AWS `g4dn.xlarge` has 4 and `g4dn.2xlarge`
has 8) can run more workers.

## Reading the result

- **Rate ≥ 31.6×:** one T4 handles the daily volume within 24 hours. Keep headroom:
  restarts, the occasional long call, and growth. At about 40× it finishes in roughly
  19 h.
- **Rate < 31.6×:** run `ceil(758.3 / (rate × hours available))` T4s, each with its
  own share of the day's files (for example, split the folder by call ID).
- **GPU utilisation low (< 70%) and CPU busy:** add vCPUs and workers, not GPUs.
- **Speaker identification takes most of the time:** if your recordings are stereo,
  with the agent and the customer on separate channels, speaker identification is not
  needed at all. Each channel is one speaker. Transcribing the two channels separately
  removes pyannote from the pipeline, which on the Mac was 44% of the time. This is
  not implemented yet.

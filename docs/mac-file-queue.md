# Processing multiple recordings on Apple Silicon

Apple M4 Pro, 12 CPU cores including 8 performance cores, 24 GB unified memory.
The benchmark ran four distinct 16 kHz mono WAV files of about 60 seconds each.
They contain synthetic Russian speech and pauses assembled from two short
recordings, with different cuts per file. This measures throughput on short
recordings. Long meetings, larger Whisper checkpoints and speaker accuracy
need separate evaluation.

## Elapsed time for all four files

Each cell gives the first batch in a fresh pool followed by the median of
three more batches with models loaded, in seconds. Lower is better.

| Engine and backend | 1 process | 2 processes | 4 processes |
|---|---:|---:|---:|
| GigaAM v4 RNNT, CPU | 4.968 / 2.578 | 4.261 / 1.882 | 4.583 / 1.597 |
| GigaAM v4 RNNT, MPS | 4.259 / 1.514 | 4.998 / 1.065 | 7.712 / 1.051 |
| GigaAM v4 RNNT, CPU with pyannote | 11.378 / 6.206 | 10.819 / 4.727 | 12.576 / 5.114 |
| Whisper tiny, faster-whisper CPU int8 | 7.954 / 6.179 | 3.028 / 1.776 | 2.430 / 1.106 |
| Whisper tiny, MLX | 5.849 / 1.682 | 2.684 / 0.854 | 2.910 / 0.669 |

The CPU budget was eight requested ASR threads in total (8, 4 or 2 per process).
The faster-whisper single-process result varied from 4.222 to 6.866 seconds.
Reducing it to two threads in a separate run gave **4.592 / 3.370 seconds**.
Against that stronger baseline, four two-thread processes were 3.05× faster
warm. GPU scheduling and pyannote threads are independent of this budget.

## Practical recommendations

- For GigaAM CPU, try two persistent workers first. Four won on warm ASR
  throughput but took longer to start. Account for a model copy per process.
- With pyannote, two processes won both the first batch and the warm median.
  Four were less predictable (4.541–9.230 seconds warm). Keep separate limits
  for ASR-only and speaker-aware jobs.
- On GigaAM MPS, keep one worker for an occasional small batch. Two warm
  workers came within 0.014 seconds of four, with less startup cost.
- On Whisper tiny, test two and four workers. Check unified memory pressure
  before using larger checkpoints. The results here do not cover large-v3.
- For mixed durations, schedule longer recordings first, as the batch CLI
  already does. Preserve input order in the UI and isolate retries by file.
  A production UI pool should retain cancellation and stall recovery.

Studio now pools ASR workers and shares one serialized pyannote instance.
These measurements predate that integration. This experiment runs the
pipeline in persistent spawned workers with stall recovery disabled. The
first measurement includes process startup, imports and model loading with
weights already on disk. Subsequent runs reuse the same pool. Timings include
audio preparation and text hashing, exclude UI rendering, export and pool
shutdown, and omit diarization except in the marked row. In that row pyannote
uses automatic device selection and runs before ASR in each process.
OS caches and background load were uncontrolled. Text hashes matched within
each backend across worker counts. They do not measure timestamps or speakers.

## Repeat the comparison

Use the full project environment with the models already downloaded and
four local Russian recordings. The script runs offline by default and emits
one JSON object per configuration. Only aggregate text hashes are logged.

```sh
.venv/bin/python scripts/benchmark_file_queue.py recordings/*.wav
.venv/bin/python scripts/benchmark_file_queue.py recordings/*.wav --modes gigaam-cpu --diarize
.venv/bin/python scripts/benchmark_file_queue.py recordings/*.wav --modes faster-whisper --workers 1 --threads 2
```

[Raw trial times and hashes](mac-file-queue.jsonl)

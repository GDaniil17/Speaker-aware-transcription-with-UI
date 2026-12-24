# 🎙️ Speaker Transcribe

**English** · [Русский](README.ru.md)

[![License: MIT](docs/badges/license.svg)](LICENSE) ![Python 3.11 | 3.12](docs/badges/python.svg) ![Platforms: macOS, Linux, Windows](docs/badges/platforms.svg) ![Runs 100% locally](docs/badges/local.svg)

Turn interviews, meetings and podcasts into text that says **who said what**, on your
own computer. Recordings never leave your machine: no cloud API, no account.

Whisper (or another local speech-recognition engine) writes the text, and
[pyannote](https://github.com/pyannote/pyannote-audio) figures out the speakers. You
check the result next to the video, fix names or lines, and download TXT, SRT, VTT,
JSON, DOCX or Markdown.

![Studio with pinned history, playback controls, a bookmarked quote and a comment](docs/screenshots/transcript-editor.png)

[Speaker Live](extension/README.md) is a browser extension that shows live subtitles over videos on websites.

## Features

- **Runs locally.** Audio and video stay on your machine; telemetry is off.
- **Speaker labels.** Every line is assigned to a speaker; rename speakers, recolour
  them or reassign a line in the editor.
- **Interactive transcript.** Click a timestamp to jump there; the video shows live
  captions; edit any line in place.
- **Subtitles and data.** Export `.txt`, `.srt`, `.vtt`, `.json`, `.docx` or `.md`, with or without
  speaker names.
- **Eight engines.** Whisper (99 languages), NVIDIA Parakeet, Canary 1B v2, Voxtral Mini 4B Realtime, Qwen3-ASR, Cohere
  Transcribe 2, SenseVoice and GigaAM (v4 for Russian and English, Multilingual-v2 for
  21 languages, v3 / v2 for Russian).
- **Uses your hardware.** Apple Silicon GPU via MLX, NVIDIA GPUs via CUDA, or the CPU.
- **Long recordings.** Process a whole file, the first N seconds or a time range; a
  run that gets stuck is retried in smaller chunks automatically.
- **English and Russian interface**, plus a `transcribe` command for scripts.

## Quick start: one command

One command downloads the project, sets up its Python environment and opens the app in
your browser at <http://127.0.0.1:8501>. Nothing has to be installed beforehand, not
even git or Python: the launcher fetches [uv](https://docs.astral.sh/uv/) and
Python 3.12 into the project folder. It needs no administrator rights and doesn't
touch the rest of your system. The first start takes a few minutes. Models are not part
of the setup: you download the one you pick from the app (see
[Two ways to run](#two-ways-to-run)).

Pick your system:

<details open>
<summary><b>🍎 macOS</b></summary>

Open **Terminal** (<kbd>⌘ Space</kbd> → type "Terminal" → <kbd>Enter</kbd>) and paste:

```bash
curl -fsSL https://github.com/GDaniil17/Speaker-aware-transcription-with-UI/archive/refs/heads/main.tar.gz | tar xz && cd Speaker-aware-transcription-with-UI-main && ./run.sh
```

That's the quick start: Whisper only, no account needed. M-series Macs on macOS 14+
use the GPU; Intel Macs use the CPU. For **speaker identification and the other
engines**, end the command with `./run.sh --full` instead (see [below](#two-ways-to-run)).

**Next time**, open Terminal in the same place and run:

```bash
cd Speaker-aware-transcription-with-UI-main && ./run.sh
```

</details>

<details>
<summary><b>🐧 Linux</b></summary>

Open a terminal and paste:

```bash
curl -fsSL https://github.com/GDaniil17/Speaker-aware-transcription-with-UI/archive/refs/heads/main.tar.gz | tar xz && cd Speaker-aware-transcription-with-UI-main && ./run.sh
```

That's the quick start: Whisper on the CPU, no account needed. For **speaker
identification, the other engines and NVIDIA GPU support**, end the command with
`./run.sh --full` instead (see [below](#two-ways-to-run)).

If `curl` is missing, install it first, e.g. `sudo apt install curl` on Debian/Ubuntu
or `sudo dnf install curl` on Fedora. On a server without a desktop, open the printed
address from another machine through an SSH tunnel:
`ssh -L 8501:127.0.0.1:8501 your-server`.

**Next time:**

```bash
cd Speaker-aware-transcription-with-UI-main && ./run.sh
```

</details>

<details>
<summary><b>🪟 Windows</b></summary>

Open **PowerShell** (<kbd>Win</kbd> → type "PowerShell" → <kbd>Enter</kbd>) and paste:

```text
iwr https://github.com/GDaniil17/Speaker-aware-transcription-with-UI/archive/refs/heads/main.zip -OutFile speaker-transcribe.zip -UseBasicParsing; Expand-Archive speaker-transcribe.zip . -Force; cd Speaker-aware-transcription-with-UI-main; .\run.bat
```

That's the quick start: Whisper on the CPU, no account needed. For **speaker
identification and the other engines**, end the command with `.\run.bat --full` instead
(see [below](#two-ways-to-run)).

**Next time**, open the `Speaker-aware-transcription-with-UI-main` folder and
double-click **`run.bat`**, or run `.\run.bat` from PowerShell in that folder. If
SmartScreen warns about the file, choose **More info → Run anyway**.

</details>

<details>
<summary><b>Prefer git?</b></summary>

```bash
git clone https://github.com/GDaniil17/Speaker-aware-transcription-with-UI.git
cd Speaker-aware-transcription-with-UI
./run.sh          # Windows: .\run.bat
```

Update later with `git pull`; the next start installs whatever changed.

</details>

Stop the app with <kbd>Ctrl</kbd>+<kbd>C</kbd> in the terminal window. What you'll
see there on the first start:

```text
Preparing Python 3.12 and the Whisper environment…
Installing Apple Silicon GPU support (MLX)…
Starting Whisper large-v3-turbo (mlx). No Hugging Face token needed.
Open http://127.0.0.1:8501 if the browser does not open. Stop with Ctrl+C.
The model downloads on your first transcription; keep this terminal open.
```

### Two ways to run

The two modes differ in which engines the app can run. Neither downloads a model in
advance: you pick an engine and a model in the sidebar and press **Download model**,
which shows the size first.

| | `./run.sh` / `run.bat` (quick start) | `./run.sh --full` / `run.bat --full` |
| --- | --- | --- |
| Engines in the app | Whisper | Whisper, Parakeet, GigaAM, SenseVoice, and Qwen3-ASR or Cohere Transcribe 2 ([one at a time](#engines-and-models)) |
| Speaker identification | — (you can still assign speakers by hand) | ✓ pyannote |
| Hugging Face account | not needed | free token, needed once for speaker identification |
| Environment on disk | `.venv-whisper/`, about 0.8 GB | `.venv/`, about 1.9 GB on a Mac; on Linux with an NVIDIA GPU, PyTorch with CUDA alone is a 2.7 GB download |
| Models | downloaded from the app when you first use one | the same |
| `transcribe` CLI | — | ✓ |

Model downloads measured on disk: Whisper `large-v3-turbo` 1.6 GB, Cohere Transcribe
2.0 4.0 GB, its Nano 0.9 GB, Qwen3-ASR 1.7B with its aligner 6.1 GB, Parakeet ~670 MB.
They are cached in `~/.cache/huggingface` and shared between both modes.

The quick start picks the fastest backend it can: the **Apple Silicon GPU (MLX)** on
M-series Macs with macOS 14+, otherwise the CPU via faster-whisper. Add `--cpu` to
force the CPU on a Mac. In full mode, engines use an NVIDIA GPU when PyTorch sees one;
on Apple Silicon, Whisper (MLX), Cohere and Qwen3-ASR use the Apple GPU, and GigaAM v4
does too unless speaker identification is using it.

### Turning on speaker identification

In full mode, turn on speaker identification and select [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) to detect up to eight speakers without a token. The instructions below apply to pyannote.

The speaker model ([pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1))
is free, but Hugging Face asks you to accept its terms before the first download:

1. Create a free account and a **read** token at <https://huggingface.co/settings/tokens>.
2. Open the [model page](https://huggingface.co/pyannote/speaker-diarization-community-1)
   and accept the conditions.
3. Start with `./run.sh --full` (or `run.bat --full`), then paste the token into
   **Settings → Hugging Face token**. You can also put it in `.env` as
   `HF_TOKEN=hf_...` so you don't have to paste it every time.

You only need the token once. After the first run the model is cached in
`~/.cache/huggingface` and works offline, and the token is never sent to the browser.

## Using the app

<img src="docs/screenshots/settings-sidebar.png" alt="Settings with GigaAM, model sizes, storage management and Nemotron speaker detection" width="260" align="right">

1. **Pick an engine and a model** in the sidebar. Whisper `large-v3-turbo` is a good
   default. Click **Download model** the first time: the button shows how much will be
   downloaded (e.g. 1.6 GB for `large-v3-turbo`), and the progress bar survives a page
   refresh.
2. **Choose the recording language**, or leave **Auto-detect** on.
3. **Identify speakers** (full mode): optionally set the minimum and maximum number
   of people.
4. **Add recordings** by selecting several audio or video files at once, or enter
   local paths, one per line. Each recording is copied to disk when processing starts.
5. Set **Audio range** if needed. The range and sidebar options apply to each file.
6. Click **Transcribe**. Under **Advanced settings → Parallel processing**,
   Auto picks a limit based on the engine, model, CPU and speaker settings.
   Choose Sequential or any file count up to the available logical CPU count. The longest files start
   first. Each result is saved independently. Retry failed recordings separately.

   Studio keeps ASR processes warm between batches. Each can hold a model copy.
   Choose Sequential for low-memory systems. Changing the limit affects the
   next batch. Speaker identification shares one pyannote instance.
7. Open **History** to switch recordings. **Pin history** keeps it open while editing.
   **Download transcript** saves only the current recording with your latest edits.
   The format selector defaults to TXT and remembers your choice in this browser.
   **Export options** controls the filename and speaker labels. Use **•••** to
   rename or reprocess. Press Ctrl/Cmd+F in the editor to search and replace.
   Speaker names, line
   assignments, text and export settings are separate for each recording.
   By default, `meeting.v2.wav` exports as `meeting.v2.srt`, `.txt`, `.vtt` or
   `.json`. Change **Export name** without renaming the original media.
8. Wait for **Saved locally**. Media, transcripts, speaker names, colors,
   assignments and export preferences reopen automatically after a restart.
9. **Configure ZIP** opens the selection dialog by default. Search by original
   filename, export name or edited text and press Enter to preselect matches.
   Choose shared formats (initially TXT), or use **Select all** and **Clear selection**.
   The library remembers the last shared selection, including an empty one.
   Expand **Individual formats** to customize recordings. Changing shared formats
   resets overrides.
   Duplicate names are numbered. The ZIP excludes source media.

Turn off **Settings → Customize ZIP** to download the whole library in the four original
formats (TXT, SRT, VTT and JSON) in one click, regardless of search.

For DOCX or Markdown, choose the format next to **Download transcript** or in **Configure ZIP**.

### Review, compare and restore

- **Review** jumps to the next repeated, overlapping, unusually dense or empty line,
  or a pause of at least 12 seconds. These are local editing hints, not confidence scores.
- **••• → Compare models** runs up to three downloaded models sequentially on the same
  selection of up to three minutes. The latest comparison is kept with the recording.
  Listen to the clip, inspect differences and optionally supply a reference for word error rate.
  Speed includes loading. Peak RAM, when available, samples Studio and its workers, excluding
  dedicated GPU memory. **Run on whole recording** uses the chosen model on the full file.
- Click a line and **Reprocess selection**. Adjust the first and last lines, preview the
  result and select **Replace selection**. Use Split to refine the boundaries. Speakers
  are assigned by overlap with existing turns. Check multi-speaker results before replacing.
- **••• → Versions** saves snapshots manually, previews differences and restores earlier
  transcripts. Reprocessing, replacing lines and restoring automatically back up the
  previous transcript and edits without copying audio. Deleting the recording deletes its versions.

To time local editing and exports on 1,200 lines, run
`.venv/bin/python scripts/benchmark_studio.py`. Add `--audio sample.wav --language en`
for one cold and three warm Whisper runs in an isolated library.

The library lives in `~/.speaker-transcribe/recordings` on the Streamlit host.
Override with `SPEAKER_LIBRARY`. Docker Compose uses `./data/.speaker-transcribe`
on the host. This single-user library is unencrypted and shared by everyone
with access to this instance. Use a trusted environment. Removing a recording
permanently deletes its library copy and edits, leaving the original intact.

**Skip silence before transcription** is optional. In the full installation,
choose Silero VAD or GigaAM VAD (first use downloads its weights). The detector
skips pauses around 0.8 seconds or longer and keeps 0.2 seconds of context on
each side. Original timestamps and a single pyannote speaker map are preserved.
Quiet speech may be missed. Off keeps the engine's usual internal segmentation.
Quick start shows only installed detectors. CLI: `--silence-filter gigaam`,
`--silence-filter silero` or `--silence-filter off` (default).

**Which model should I choose?** in Settings recommends an engine for the recording language and your computer, and lists
every language each engine supports. The **EN/RU** switch next
to *Settings* changes the interface language only, not the recording language.

<br clear="right">

### Editing and library

Search within a recording, then replace one match or all matches. Place the caret
inside a line to split it. Split times are estimated from the caret position.
Merging retains the first speaker. Undo and redo survive recording switches in the
same tab while browser session storage is available. Use versions for long-term history.

- **Click a word** to seek. Playback highlights the current word. For Whisper,
  enable **Advanced Whisper parameters → Word timestamps** before transcription.
  This slower option is off by default. Edited lines and recordings without
  word timestamps use estimates based on text position.
- Enable **Editor tools → Edit timecodes**, select a line and drag the gold
  handles on the waveform. The handles are hidden by default. Zoom in with **+** for finer control.
- **Editor tools** includes speaker and bookmark filters, continuous text and
  speaker merging. Merging reassigns all lines from the left speaker to the right.
  Search and replace follow filters. Downloads include the complete transcript.
- Click **☆** to bookmark a line or select a line and click **Comment**.
  Notes and bookmarks stay in the local draft and are excluded from exports.
- Choose **0.5–3×** playback and optional pause after each line below the player.
  Use **⛶** for full screen.
- Outside input fields in the editor, press **Space** to play or pause, **← / →**
  to seek five seconds, **↑ / ↓** to select lines, **B** to bookmark and **F**
  for full screen. **Ctrl/⌘ + F** opens search.

Sort by date, name or duration. Use the
••• menu to rename a recording. Click **×** beside any recording and confirm
to delete its local copy, transcript, edits, waveform cache and playback previews.
The imported original and shared models stay in place. Older items may lack duration data.

Studio starts with **Settings** and **History** collapsed. Select a preset before processing a batch. Interview sets exactly two
speakers, Meeting sets 2–8, and Lecture disables diarization. Presets enable
Silero VAD when available, falling back to GigaAM VAD. Quick start only shows
compatible presets. Manual changes to VAD or speaker settings select Custom.

FFmpeg computes waveform peaks in streaming blocks. Click the waveform to seek
or use the arrow keys to move five seconds. Zoom with + and − around playback.
The first open of a long recording may take time. Streamlit limits static files to
200 MiB. MP4, M4V and WebM files between 200 and 350 MiB use the in-memory
media endpoint. Larger recordings and other oversized formats use audio-only
previews. An MP3 fallback is available when the browser cannot decode video.
Keep static serving enabled for audio previews.

### Reprocessing and dictionaries

Select words within a line and click **Reprocess selection**. Times use model timestamps
when available and character positions otherwise. Listen and adjust the boundaries in seconds. Preview
the edited line before replacing it. The original is saved as a version.
For multiple lines, select a range of complete lines up to three minutes.

In **Settings → Dictionaries**, give the dictionary a name, enter one term or rule
per line, then save and activate. For the CLI use UTF-8 TXT and `--dictionary terms.txt`.

```text
Anna Smith
PostgreSQL
post grass => PostgreSQL
```

**Whisper and Qwen3-ASR** receive terms and rule targets as comma-separated hints.
Use plain text for a manual `--prompt`, e.g. `Anna Smith, PostgreSQL`, without
instructions or JSON. Hints do not guarantee spelling. **All engines** apply
case-insensitive whole-word or phrase replacements (`old => new`) once after ASR.
GigaAM, Parakeet, Cohere, SenseVoice, Canary and Voxtral support replacements only.

## Engines and models

| Engine | Model | Languages | Full mode (`--full`) |
| --- | --- | --- | --- |
| **Whisper** | `tiny` … `large-v3`, `large-v3-turbo`, `distil-*` | 99, multilingual | included |
| [Canary 1B v2](https://huggingface.co/nvidia/canary-1b-v2) | `canary-1b-v2` | 25, select the language. Translation to or from English | Install engine |
| [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | `Voxtral-Mini-4B-Realtime-2602` | 13, auto-detected. File mode | Install engine |
| **Parakeet** (NVIDIA) | `parakeet-tdt-0.6b-v3` | 25 European, auto-detected | included |
| **Qwen3-ASR** | `Qwen3-ASR-1.7B` + forced aligner | 30 | installed by default; replaced by Cohere if you install it |
| **Cohere Transcribe 2** | `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano` | 14 including Japanese, auto-detection available | **Install engine** in the app; replaces Qwen3-ASR |
| **SenseVoice** | `SenseVoiceSmall` | Chinese, Cantonese, English, Japanese, Korean | included |
| **GigaAM v4** (Sber) | `gigaam-v4-rnnt` (default), `gigaam-v4-ctc` | Russian, English | included (PyTorch) |
| **GigaAM Multilingual-v2** (Sber) | `gigaam-multilingual-v2-rnnt` | 21 languages (CIS and European), auto-detected | included (PyTorch) |
| **GigaAM v3** (Sber) | `gigaam-v3-e2e-rnnt`, `gigaam-v3-e2e-ctc`, `gigaam-v3-rnnt`, `gigaam-v3-ctc` | Russian | included |
| **GigaAM v2** (Sber) | `gigaam-v2-rnnt`, `gigaam-v2-ctc` | Russian | included |

Qwen3-ASR needs Transformers 4.x and Cohere Transcribe 2 needs 5.x, so only one of
them can be installed at a time. `./run.sh --full` / `run.bat --full` installs Qwen3-ASR
on the first start. To use Cohere, pick it in the sidebar and press **Install engine**:
the app warns that this removes Qwen3-ASR, and later `--full` starts keep Cohere.
Switching back works the same way. Installing any other engine keeps whichever of the two
you have. From a terminal: `make install-cohere` or `make install-qwen3-asr`.

If you set the project up with a plain `uv sync` instead of `--full`, SenseVoice,
Qwen3-ASR and Cohere are missing; the **Install engine** button adds them.

The CLI takes `--engine cohere --model cohere-transcribe-2.0-nano --language ja`.

| Language | CPU only | Mac with Apple chip | NVIDIA GPU |
| --- | --- | --- | --- |
| Russian | GigaAM `gigaam-v4-rnnt` · 130× | GigaAM `gigaam-v4-rnnt` · 182× | GigaAM `gigaam-v4-rnnt` |
| English | Parakeet `parakeet-tdt-0.6b-v3` · 30× | Cohere `cohere-transcribe-2.0` · 23× | Cohere `cohere-transcribe-2.0` |
| Japanese | Cohere `cohere-transcribe-2.0` · 7× | Cohere `cohere-transcribe-2.0` · 23× | Cohere `cohere-transcribe-2.0` |
| Chinese and Cantonese | SenseVoice `SenseVoiceSmall` | Qwen3-ASR `Qwen3-ASR-1.7B` · 8.6× | Qwen3-ASR `Qwen3-ASR-1.7B` |
| Korean | SenseVoice `SenseVoiceSmall` | Cohere `cohere-transcribe-2.0` · 23× | Cohere `cohere-transcribe-2.0` |
| German, French, Spanish, Italian, Dutch, Polish, Portuguese, Greek | Parakeet `parakeet-tdt-0.6b-v3` · 30× | Cohere `cohere-transcribe-2.0` · 23× | Cohere `cohere-transcribe-2.0` |
| Arabic and Vietnamese | Cohere `cohere-transcribe-2.0` · 7× | Cohere `cohere-transcribe-2.0` · 23× | Cohere `cohere-transcribe-2.0` |
| Ukrainian, Czech, Swedish and other EU languages | Parakeet `parakeet-tdt-0.6b-v3` · 30× | Parakeet `parakeet-tdt-0.6b-v3` · 30× | Parakeet `parakeet-tdt-0.6b-v3` |
| Kazakh, Uzbek, Georgian, Armenian and other CIS languages | GigaAM `gigaam-multilingual-v2-rnnt` · 59× | GigaAM `gigaam-multilingual-v2-rnnt` · 100× | GigaAM `gigaam-multilingual-v2-rnnt` |
| Other languages, or not sure | Whisper `large-v3-turbo` · 5× | Whisper `large-v3-turbo` · 9× | Whisper `large-v3-turbo` |

The number after a model is its speed: × real time, measured on an Apple M4 Pro (its CPU for *CPU only*; for *Mac*, whatever the engine runs on there by default); a four-core laptop can be several times slower, and NVIDIA GPUs were not measured. **Which model should I choose?** in Settings shows the same picks with an alternative, the reason and the download size, and applies a pick in one click. When the recording language has a better engine than the selected one, the sidebar offers to switch under the language selector.

Notes:

- **Speed:** on an M-series Mac, Whisper `large-v3-turbo` handles an hour of audio in
  a few minutes. On an older CPU, try `small` first.
  CPU Whisper now uses up to eight performance/physical cores; override with
  `--cpu-threads N` (`0` = auto). Batched Whisper chunks are limited to 30 seconds
  so longer configured chunks cannot silently discard audio.
- **Cohere Transcribe 2 and Qwen3-ASR** decode 20–28-second windows that end at the
  quietest moment, so a cut rarely splits a word, and Cohere trims decoder loops. On a
  24-minute Japanese anime episode with background music, measured on an M-series Mac,
  Cohere 2.0 made 33.8 % character errors in 62 s and Qwen3-ASR 39.6 % in 168 s.
  Qwen3-ASR runs in bfloat16 on the Apple GPU and used 10–18 GB of memory.
- **Parakeet** detects the language itself, so the language selector is disabled. It
  runs on the CPU through ONNX out of the box (~670 MB, about 2 s for a minute of
  audio on an M-series Mac). Optional faster backends: `uv sync --inexact --extra
  parakeet-mlx` for the Apple Silicon GPU, or `--extra parakeet` (NVIDIA NeMo, several
  GB) for CUDA. The sidebar shows which one is in use.
- **GigaAM**: choose **GigaAM version** (v4, Multilingual-v2, v3 or v2), then the model.
  v4 uses the official [GigaAM](https://github.com/salute-developers/GigaAM)
  PyTorch backend on CPU, CUDA or the Apple GPU, with Russian/English recognition, punctuation,
  capitals and word timestamps. `gigaam-v4-rnnt` is the default; CTC is also available.
  RNN-T downloads about 486 MB and CTC about 472 MB; streaming uses the same weights.
  `gigaam-multilingual-v2-rnnt` (about 1.6 GB) runs on the same optimized v4 path and
  recognizes 21 languages: Russian, English, Kazakh, Kyrgyz, Uzbek, Belarusian, French,
  Spanish, Bashkir, Georgian, Armenian, Romanian, Turkmen, Azerbaijani, Tajik, German,
  Italian, Dutch, Polish, Portuguese and Tatar. Pick one, or leave **Auto-detect**.
  It is about 2.2× slower than v4 on CPU (59× vs 130× real time); see
  [Multilingual-v2 measurements](docs/gigaam-multilingual-v2-performance.md).
  v2/v3 retain their int8 ONNX backend and Russian-only language selection.
  Official v4 checkpoints are downloaded separately into `$HF_HOME/gigaam`
  (normally `~/.cache/huggingface/gigaam`); override with `GIGAAM_CACHE_DIR`.
  Both backends split long recordings with Silero VAD and support speaker attribution.
  On Apple CPUs, v4 decodes up to eight independent pieces in parallel using one
  shared model and one PyTorch thread per piece. Use `--gigaam-workers 1` for serial
  execution or `--gigaam-workers N` to override (`0` = auto). Other CPUs default to
  serial execution; CUDA keeps its existing execution path.
  On Apple Silicon, v4 and Multilingual-v2 use the Apple GPU (MPS, batches of eight
  pieces, same text as the CPU) when diarization is off or on the CPU: Multilingual-v2
  ASR is 1.7× faster there. When diarization uses the GPU, ASR stays on the CPU so the
  two overlap. `--gigaam-device mps` or `cpu` overrides this (`auto` is the default).
  [Streaming API research (Russian)](docs/gigaam-v4-streaming.md) covers a separate
  prototype; the app transcribes uploaded files.
  [Offline performance measurements](docs/gigaam-v4-performance.md) include before/after
  timings and reproduction commands.
  [CPU scheduling measurements](docs/cpu-optimization-options.md) cover the additional
  parallel decoding and Whisper thread tuning.
- **Speaker diarization** runs the WeSpeaker embedding trunk once per 10-second
  window instead of once per local speaker. On the same 86-minute recording this cut
  embeddings from 3:17 to 1:11 and the full GigaAM run from 4:24 to 2:16 (1.94×), with
  identical segments; see [speaker embedding measurements](docs/speaker-embedding-performance.md).
  When diarization runs on MPS/CUDA and ASR on the CPU, the two now run at the same
  time and speakers are attributed afterwards (2:16 → 1:33, identical segments);
  `--parallel-diarization on|off` overrides the `auto` choice.
- **Licences:** each model has its own licence; check the model page before
  commercial use.

See [Mac file queue benchmarks](docs/mac-file-queue.md) for timings with one, two and four processes.

## Command line

Canary, Voxtral and Nemotron share an isolated `.venv-speech` environment.
Install it in full mode or via uv from the project root.
Canary and Voxtral timestamps follow audio windows and are approximate.
The last command measures one cold and three warm runs on your recording.

```bash
uv run --no-sync python -m speaker_transcribe.speech_env
uv run --no-sync transcribe --input interview.wav --engine canary --language en --diarizer nemotron
uv run --no-sync transcribe --input interview.wav --engine voxtral --no-diarize
uv run --no-sync python scripts/benchmark_studio.py --audio interview.wav --engine canary --language en --nemotron
```

Available after `./run.sh --full` (or `uv sync`):

```bash
uv run transcribe --input interview.mp3                     # whole file → interview.txt + .srt
uv run transcribe --input meeting.mp4 --start 120 --duration 90 --formats txt json srt vtt
uv run transcribe --input lecture.m4a --language en --no-diarize --out-dir transcripts
uv run transcribe --engine gigaam --input call.wav           # GigaAM v4 RNN-T (default)
uv run transcribe --engine gigaam --model gigaam-v4-ctc --language en --input call.wav
uv run transcribe --engine gigaam --model gigaam-multilingual-v2-rnnt --language kk --input call.wav
uv run transcribe --engine gigaam --model gigaam-v2-rnnt --input call.wav
uv run transcribe --list-models                             # engines, models, install hints
```

`--help` lists every option, including decoder settings and stall recovery.

## Google Colab (free GPU)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GDaniil17/Speaker-aware-transcription-with-UI/blob/main/notebooks/colab_gpu.ipynb)

[`notebooks/colab_gpu.ipynb`](notebooks/colab_gpu.ipynb) runs the app on a Colab NVIDIA GPU:
install, Hugging Face token from Colab secrets (`HF_TOKEN`), upload or Drive file,
model and language choice, transcription with speakers, and a zip of TXT / SRT / VTT /
JSON. An optional cell opens the full web interface through Colab's port proxy, and
models can be cached in Google Drive between sessions.

## HTTP API on a GPU server

`transcribe-api` (install with `uv sync --extra api`) serves `POST /transcribe`: upload
a recording, get the speaker-labelled transcript as JSON, TXT, SRT or VTT. It requires
a bearer token (`API_TOKEN`), runs requests one at a time and keeps the model loaded
between them. [Deploying it with Docker on a cloud NVIDIA T4](docs/deploy-gpu-api.md)
uses `Dockerfile.api`.

## Docker

```bash
docker compose up --build        # or: make docker-up
```

Then open <http://localhost:8501>. Put recordings in `./data` and refer to them as
`/data/<file>` in the app. Models are cached in `./hf_cache`, and `HF_TOKEN` is read
from your shell or `.env`. The image runs on the CPU.

## Long recordings and stall recovery

Sometimes a long file gets stuck: the engine loops on a repetitive stretch, or one
huge decode never returns. When a run makes no progress for 10 minutes, it is stopped
and the audio is retried in 5-, then 2-, then 1-minute chunks. Change this under
**Advanced settings → Recovery for long files**, or with `--stall-timeout`,
`--chunk-ladder "5, 2, 1"`, `--chunk-first` and `--fail-on-stall` in the CLI.
Speaker identification always runs over the whole file, so speaker labels stay
consistent across chunks.

## Privacy

Everything runs locally. The app listens on `127.0.0.1` only (Docker excepted), and
the library retains each recording until you delete it. pyannote's usage metrics are turned off
(`PYANNOTE_METRICS_ENABLED=false`), as are Streamlit's usage statistics. The network
is used only to download the launcher tools, Python packages and models.

## Troubleshooting

<details>
<summary><b>macOS: "permission denied" or "cannot be opened"</b></summary>

Run `bash run.sh` instead of `./run.sh`. The ZIP download drops the executable bit.
</details>

<details>
<summary><b>Windows: "running scripts is disabled on this system"</b></summary>

Start the app with `run.bat`, not `run.ps1`. The batch file allows the script for that
one run without changing your system settings.
</details>

<details>
<summary><b>Speaker identification: "token required" or "403"</b></summary>

Accept the conditions on the [model page](https://huggingface.co/pyannote/speaker-diarization-community-1)
with the same account the token belongs to, then try again. You only need the token
for the first download.
</details>

<details>
<summary><b>The GPU is not used</b></summary>

- **Mac:** MLX needs Apple Silicon and macOS 14+. Run Terminal natively, not under
  Rosetta. If the GPU fails mid-run, restart with `./run.sh --cpu`.
- **NVIDIA:** use `--full`. faster-whisper also needs the CUDA 12 cuBLAS and cuDNN 9
  libraries; see the [faster-whisper docs](https://github.com/SYSTRAN/faster-whisper#gpu).
</details>

<details>
<summary><b>Slow or running out of memory</b></summary>

Choose a smaller model (`small`, `base`), test with **Audio range → First N seconds**,
or turn off speaker identification.
</details>

<details>
<summary><b>Port 8501 is busy</b></summary>

The launchers pick the next free port (8502, 8503, …) and print the address.
</details>

## Contributing

Contributions are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers the dev setup,
the code layout and how to add an engine or a translation.

## Acknowledgements

Built on [Whisper](https://github.com/openai/whisper),
[faster-whisper](https://github.com/SYSTRAN/faster-whisper),
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper),
[pyannote.audio](https://github.com/pyannote/pyannote-audio),
[NVIDIA NeMo / Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
[Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
[SenseVoice](https://github.com/FunAudioLLM/SenseVoice),
[GigaAM](https://github.com/salute-developers/GigaAM) (official v4 backend),
[onnx-asr](https://github.com/istupakov/onnx-asr) (GigaAM v2/v3 and Parakeet),
[Streamlit](https://streamlit.io) and [uv](https://github.com/astral-sh/uv).

## License

[MIT](LICENSE). The models are downloaded separately and keep their own licences.

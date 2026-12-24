# Speaker Live

**English** · [Русский](README.ru.md)

Live subtitles for videos on websites. A browser extension takes the sound of the video, and a program on your own computer turns it into text. Nothing is sent to a cloud service.

![A video with a recognised English line and the video's own Russian subtitles below it](docs/player.png)

The white line is recognised from speech. The green one comes from the video's own subtitles or from your SRT/VTT file. Speaker Live does not translate.

- [What you need](#what-you-need)
- [Install](#install)
- [Watch with subtitles](#watch-with-subtitles)
- [Settings](#settings)
- [If something goes wrong](#if-something-goes-wrong)
- [How it works](#how-it-works)
- [Development](#development)

## What you need

- Windows 10/11 x64, or a Mac with an Apple chip (M1 or newer). Intel Macs are not supported.
- Chrome, Edge or Firefox.
- Internet for the first start and about 10 GB of free disk space.

You do not need to install Python or download models yourself.

> The Windows starter has not been tried on a real PC yet. If it fails, please open an issue with the text from its window.

## Install

### Step 1. Download

1. Open [the project page](https://github.com/GDaniil17/Speaker-aware-transcription-with-UI), click **Code → Download ZIP**.
2. Unpack the archive into a folder with a short path, for example `C:\Speaker`.

### Step 2. Start the program

Open the `extension` folder and double-click the file for your system.

| System | File | If the system blocks it |
|---|---|---|
| Windows | `Start.bat` | Click **More info → Run anyway** |
| Mac | `Start.command` | **System Settings → Privacy & Security → Open Anyway** |

The first start downloads Python, the libraries and a speech model, and shows the progress. If the download stops, open the same file again and it continues. Wait for this line and **keep the window open**:

```text
Cohere Transcribe 2 готова. Не закрывайте это окно.
```

It means "ready, do not close this window".

### Step 3. Add the extension to your browser

Start the program once before this step: it creates the folder you are about to choose.

**Chrome or Edge**

1. Open `chrome://extensions` (in Edge, `edge://extensions`).
2. Turn on **Developer mode**.
3. Click **Load unpacked** and choose the folder `extension/dist/chromium`.

![The Chrome extensions page with developer mode on and Speaker Live added](docs/chrome-extensions.png)

**Firefox**

1. Open `about:debugging#/runtime/this-firefox`.
2. Click **Load Temporary Add-on** and choose `extension/dist/firefox/manifest.json`.

Firefox removes temporary add-ons when it closes, so repeat this after a restart.

## Watch with subtitles

1. Start the program (step 2) if it is not running.
2. Open a page with a video and press play.
3. Click the Speaker Live icon. The top box should end with **готово** (ready).
4. Choose the language spoken in the video and click **Запустить** (Start).

| Before the start | While it works |
|---|---|
| <img src="docs/popup-ready.png" width="300" alt="Extension window, model ready"> | <img src="docs/popup-running.png" width="300" alt="Extension window with recognition speed and prepared subtitles"> |

While it works, the window shows:

- **Распознавание** is the recognition speed. ×26 means 26 seconds of sound are processed in one second.
- **Просмотр** is the playback speed.
- **Запас субтитров** is how much is prepared ahead. The white mark on the bar is your position.

To change a setting, choose it and click **Запустить** again. **Остановить** (Stop) removes the subtitles. To free the memory used by the model, close the program window.

## Settings

The extension window is in Russian. This is what each field does.

| Field | Meaning | Choices |
|---|---|---|
| **Модель** | Speech model | Cohere Transcribe 2 or Whisper Turbo v3 |
| **Язык речи** | Language spoken in the video | Automatic or a specific language |
| **Поиск речи** | Speech detector | **Обычный** (standard) or **GigaAM VAD** |
| **Вторая строка** | Second line | Video's subtitles, off, or an SRT/VTT file |

### Which model to choose

| Model | Download | Good for |
|---|---|---|
| Cohere Transcribe 2, default | 4.3 GB | 14 languages, **not Russian**. Needs 4–9 GB of free memory on a processor |
| Whisper Turbo v3 | about 1.6 GB | Russian and other languages, slower computers |

A model is downloaded when you first choose it. To avoid downloading Cohere at all, make the first start from a terminal in the `extension` folder:

```text
Start.bat --warm whisper
./Start.command --warm whisper
```

### When to turn on GigaAM VAD

It finds the parts where people speak and skips music and silence. Try it if lines appear during music or if recognition is too slow. Very quiet speech and singing may be skipped too. The detector is included in the project.

### Processor or graphics chip

On a Mac, recognition runs on the graphics chip. On Windows it runs on the processor. At start the program checks whether 8-bit arithmetic is faster on your computer and uses it if so. Cohere then takes about 4 GB of memory instead of 8.5. Add `--cpu` to use the processor on a Mac.

Character errors on one 24-minute Japanese episode with Cohere:

| Mode | Errors |
|---|---|
| Original model | 27.1% |
| 8-bit arithmetic (simulated on a graphics chip) | 26.9% |
| Skipping silence, automatic on a processor | 27.5% |
| GigaAM VAD | 27.3% |

These are results for one recording. Speed on Windows has not been measured.

## If something goes wrong

<img src="docs/popup-offline.png" width="300" align="right" alt="Extension window when the program is not running">

**"Speaker Live не запущен на компьютере".** The program is not running. Do step 2 and wait until it is ready. The steps shown in the window mention `Start-Windows.bat` and `Start-Mac.command`; in a copy from GitHub these are `extension/Start.bat` and `extension/Start.command`.

**"Port is busy" message at start.** Speaker Live is already running in another window. Use that one or close it.

**Subtitles are a few seconds late.** The site does not let the extension read the sound in advance, so it is recorded during playback. The window says **«с задержкой»** in this case.

**No subtitles in the first seconds.** After a start or a jump in the video, the first block needs a moment.

**The video is not found or its sound is unavailable.** Press play first. Protected (DRM) videos and some embedded players cannot be read.

**Subtitles disappear in full screen.** Some sites expand only the video itself. Use the windowed mode there.

**The extension asks for a key.** This happens if it was loaded from another folder. Open **Как запустить на компьютере → Ввести ключ вручную** and paste the key from the program window. Do not share `extension/.key` or `key.json`.

**Windows reports a missing VCRUNTIME or MSVCP.** Install the [Microsoft Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).

<br clear="right">

## How it works

1. After you click Start, the extension finds the largest playing video on the page, including embedded players. If the player belongs to another site, it asks for access to that site only.
2. It looks for the HLS playlist the player has loaded and reads the sound up to three minutes ahead. For an ordinary MP4/WebM file, the local program reads the required part by its address.
3. The sound goes to the program at `127.0.0.1:8786`, protected by a key. A temporary WAV file is deleted after each block.
4. The text returns with timestamps and appears at the right moment.

If the stream is encrypted, live, uses DASH or cannot be loaded again, the extension records the sound during playback. The microphone is never used. One model serves all tabs, so keep to one tab for a steady speed.

## Development

On macOS and Linux with [uv](https://docs.astral.sh/uv/) installed, run from the repository root:

| Command | Purpose |
|---|---|
| `make -C extension run` | Start from source, `WARM=whisper` selects the model |
| `make -C extension build` | Build both browser versions into `extension/dist` |
| `make -C extension test` | Run the tests |
| `make -C extension bundle` | Build `dist/Speaker-Live.zip` to pass to another computer |

`extension/benchmark.py` measures subtitle delay in Chrome on a short clip with Japanese speech:

```bash
cd extension && uv run python benchmark.py clip.mp4 10.8 cohere@6 cohere@7 cohere@8
```

The second argument is the start of the checked line, the number after `@` is the starting position. The browser uses a temporary profile.

The speech detector `vad/gigaam-vad.onnx` is exported from [GigaAM](https://github.com/salute-developers/GigaAM) (MIT, see [the license](vad/GigaAM-LICENSE)).

"""Authenticated local endpoint for the extension. One resident model at a time."""

import argparse
import contextlib
import gc
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
HOST = "127.0.0.1"
PORT = 8786
MAX_MEDIA = 48_000_000
MAX_SECONDS = 40


def public(url):
    try:
        parts = urlsplit(url)
        if (
            parts.scheme not in ("https", "http")
            or not parts.hostname
            or parts.username is not None
        ):
            return False
        addresses = socket.getaddrinfo(parts.hostname, parts.port or 443)
        return bool(addresses) and all(ipaddress.ip_address(a[4][0]).is_global for a in addresses)
    except (ValueError, OSError, UnicodeError):
        return False


def decode(source, data=None):
    """Convert encoded media to 16 kHz mono PCM. Playlists cannot open local files."""
    from speaker_engine.audio import get_ffmpeg

    protocols = "pipe" if data is not None else "http,https,tcp,tls"
    return subprocess.run(
        [get_ffmpeg(), "-v", "error", "-protocol_whitelist", protocols, *source]
        + ["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-t", str(MAX_SECONDS)]
        + ["-f", "s16le", "pipe:1"],
        **({"stdin": subprocess.DEVNULL} if data is None else {"input": data}),
        stdout=subprocess.PIPE,
        timeout=25,
        check=True,
    ).stdout


def decode_url(body):
    item = json.loads(body)
    start, duration = float(item["start"]), float(item["duration"])
    referer = str(item["referer"])
    if not (0 <= start < 1e6 and 0 < duration <= MAX_SECONDS) or re.search(r"[\r\n]", referer):
        raise ValueError("Invalid range")
    if not public(item["url"]):
        raise ValueError("Invalid address")
    return decode(
        ["-rw_timeout", "10000000", "-user_agent", "Mozilla/5.0"]
        + ["-headers", f"Referer: {referer}\r\n"]
        + ["-ss", str(start), "-t", str(duration), "-i", item["url"]]
    )


MODELS = {
    "cohere": ("cohere-transcribe-2.0", "Cohere Transcribe 2"),
    "whisper": ("large-v3-turbo", "Whisper Turbo v3"),
}
# MLX and Torch keep per-thread state, so one thread does all model work.
MODEL_THREAD = ThreadPoolExecutor(1)
CPU_ONLY = False


def settings(engine, lang=""):
    from speaker_engine.config import Settings

    forced = {"device": "cpu", "compute_type": "int8", "backend": "faster-whisper"}
    return Settings(
        **(forced if CPU_ONLY else {}),
        engine=engine,
        language=lang or None,
        diarize=False,
        whisper_model=MODELS[engine][0],
        condition_on_previous_text=False,
    )


def validate(engine, lang, vad=""):
    from speaker_engine.catalog import COHERE_LANGUAGES, WHISPER_LANGUAGES

    if engine not in MODELS or (
        lang and lang not in (COHERE_LANGUAGES if engine == "cohere" else WHISPER_LANGUAGES)
    ):
        raise ValueError("Unsupported model/language")
    if vad not in ("", "gigaam"):
        raise ValueError("Unknown speech detector")


def release_other(engine):
    """Never keep two large models in memory."""
    if engine == "cohere":
        holder = sys.modules.get("mlx_whisper.transcribe")
        if holder and holder.ModelHolder.model is not None:
            import mlx.core as mx

            holder.ModelHolder.model = holder.ModelHolder.model_path = None
            mx.clear_cache()
        return
    from speaker_engine.engines import common

    if (common._MODEL_CACHE.get("key") or ("",))[0] == "cohere":
        import torch

        common._MODEL_CACHE.clear()
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def speech_spans(pcm, threshold=0.5):
    """Speech intervals in seconds, by the Silero detector bundled with faster-whisper."""
    import numpy as np
    from faster_whisper.vad import get_speech_timestamps

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    found = get_speech_timestamps(samples, threshold=threshold)
    return [(s["start"] / 16000, s["end"] / 16000) for s in found]


def speech_pieces(spans, duration, margin=0.4, gap=2.0):
    """Padded speech intervals. Pauses shorter than `gap` stay, as they carry context."""
    pieces = []
    for start, end in spans:
        start, end = max(0, start - margin), min(duration, end + margin)
        if pieces and start - pieces[-1][1] < gap:
            pieces[-1] = (pieces[-1][0], end)
        else:
            pieces.append((start, end))
    return pieces


def fit_to_speech(rows, spans, margin=0.2):
    """Drop lines invented over silence and trim the rest to the detected speech."""
    result = []
    for row in rows:
        heard = [(a, b) for a, b in spans if a < row["end"] and b > row["start"]]
        if heard:
            start = max(row["start"], heard[0][0] - margin)
            result.append({**row, "start": start, "end": min(row["end"], heard[-1][1] + margin)})
    return result


def gigaam_spans(pcm):
    import numpy as np

    from vad.gigaam import speech_spans as detect

    return detect(np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768)


def recognize(pcm, engine, lang, vad=""):
    config = settings(engine, lang)
    release_other(engine)
    if engine == "cohere":
        from transformers.utils import logging

        from speaker_engine.engines.cohere import load_model

        logging.set_verbosity_error()
        _, model = load_model(config)
        # Bound decoding on music/noise in proportion to the block length.
        model.generation_config.max_new_tokens = 96 if len(pcm) <= 160000 else 448
        if not pcm or not any(pcm):
            return []
    spans = None
    if vad == "gigaam":
        spans = gigaam_spans(pcm)
    elif engine == "whisper" and config.backend == "mlx":
        # MLX Whisper has no silence filter of its own.
        spans = speech_spans(pcm)
    elif engine == "cohere" and config.device == "cpu" and len(pcm) > 160000:
        # A processor gains more from skipping silence than from anything else. The low
        # threshold keeps quiet speech: on a 24-minute episode CER moved 27.1 -> 27.5 %
        # while 37 % of the audio was skipped.
        spans = speech_spans(pcm, 0.3)
    if spans is None:
        return decode_speech(pcm, config)
    if not spans and LOADER.ready(engine):
        return []
    if engine == "whisper":
        config.word_timestamps = True
        config.vad_filter = vad != "gigaam"
        return fit_to_speech(decode_speech(pcm, config), spans)
    rows = []
    for start, end in speech_pieces(spans, len(pcm) / 32000):
        part = pcm[2 * int(start * 16000) : 2 * int(end * 16000)]
        for row in decode_speech(part, config):
            rows.append({**row, "start": row["start"] + start, "end": row["end"] + start})
    return rows


def decode_speech(pcm, config):
    from speaker_engine.engines import transcribe

    with TemporaryDirectory() as folder:
        path = Path(folder) / "chunk.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes(pcm)
        return [
            {"start": r.start, "end": r.end, "text": r.text}
            for r in transcribe(path, config, [], {}, None)
            if r.text.strip()
        ]


def draw(label, fraction, tail=""):
    done = round(24 * fraction)
    line = f"{label} [{'█' * done}{'░' * (24 - done)}] {fraction:4.0%} {tail}"
    print("\r" + line[:110].ljust(110), end="", flush=True)


class Loader:
    """Download and load the requested model in the background, with progress for the popup."""

    def __init__(self):
        self.guard = threading.Lock()
        self.turn = threading.Lock()
        self.info = {"engine": None, "stage": "idle", "fraction": None, "text": ""}

    def ready(self, engine):
        info = self.info
        return info["engine"] == engine and info["stage"] == "ready"

    def report(self, engine, stage, text, fraction=None):
        with self.guard:
            if self.info["engine"] == engine:
                self.info = {"engine": engine, "stage": stage, "fraction": fraction, "text": text}

    def request(self, engine):
        with self.guard:
            if self.info["engine"] == engine and self.info["stage"] != "error":
                return
            self.info = {
                "engine": engine,
                "stage": "wait",
                "fraction": None,
                "text": f"{MODELS[engine][1]} · ждём завершения предыдущей загрузки",
            }
        threading.Thread(target=self.run, args=(engine,), daemon=True).start()

    def run(self, engine):
        name = MODELS[engine][1]
        with self.turn:
            if self.info["engine"] != engine:
                return
            try:
                self.report(engine, "check", f"{name} · проверка файлов")
                self.download(engine, name)
                if self.info["engine"] != engine:
                    return
                print(f"{name} · загрузка в память…", flush=True)
                self.report(engine, "load", f"{name} · загрузка в память")
                MODEL_THREAD.submit(recognize, bytes(96000), engine, "en").result()
                (ROOT / ".model").write_text(engine)
                self.report(engine, "ready", f"{name} · готово", 1)
                print(f"{name} готова. Не закрывайте это окно.", flush=True)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                self.report(
                    engine,
                    "error",
                    f"{name} · не удалось подготовить модель ({type(exc).__name__}). "
                    "Проверьте интернет и место на диске",
                )

    def download(self, engine, name):
        from speaker_engine.model_downloads import model_is_cached, model_repos

        config = settings(engine)
        if model_is_cached(engine, config.whisper_model, config.backend):
            return

        def progress(done, total, speed):
            size = f"{done / 1e9:.2f} из {total / 1e9:.2f} ГБ"
            if speed > 200_000:
                left = (total - done) / speed
                size += f" · {speed / 1e6:.1f} МБ/с"
                size += f" · ещё {left / 60:.0f} мин" if left > 90 else f" · ещё {left:.0f} с"
            draw(f"Загрузка {name}", done / total, size)
            self.report(engine, "download", f"Загрузка {name} · {size}", done / total)

        for repo, files in model_repos(engine, config.whisper_model, config.backend):
            fetch(repo, files, progress)
        print(flush=True)


def fetch(repo, files, progress, every=0.5):
    """Download a snapshot, reporting (bytes, total, recent bytes per second)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm

    from speaker_engine.hub import remote_size

    bars = []

    class Bar(tqdm):
        # The Hub counts received and written bytes on separate bars.
        def __init__(self, *args, **kwargs):
            # Otherwise the counters stand still when output is not a terminal.
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            if kwargs.get("unit") == "B":
                bars.append(self)

        def display(self, *args, **kwargs):
            pass

    size = remote_size(repo, files)
    samples = deque(maxlen=20)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(snapshot_download, repo, allow_patterns=files, tqdm_class=Bar)
        while not job.done():
            done = max((bar.n or 0 for bar in bars), default=0)
            total = size or max((bar.total or 0 for bar in bars), default=0)
            samples.append((time.monotonic(), done))
            seconds = samples[-1][0] - samples[0][0]
            speed = (done - samples[0][1]) / seconds if seconds > 1 else 0
            if total:
                progress(min(done, total), total, speed)
            wait([job], timeout=every)
        job.result()
    if size:
        progress(size, size, 0)


LOADER = Loader()


class Server(ThreadingHTTPServer):
    # On Windows address reuse would let two copies share the port.
    allow_reuse_address = os.name != "nt"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, **data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        token = self.headers.get("Authorization", "").encode()
        if self.headers.get("Host") != f"{HOST}:{PORT}" or not secrets.compare_digest(
            token, f"Bearer {self.server.key}".encode()
        ):
            return self.reply(403)
        if self.path == "/ping":
            return self.reply(200, ok=True, ahead=True, vad=["gigaam"], model=LOADER.info)
        engine = self.headers.get("Model")
        if self.path == "/load":
            if engine not in MODELS:
                return self.reply(400)
            LOADER.request(engine)
            return self.reply(200, model=LOADER.info)
        try:
            n = int(self.headers.get("Content-Length", 0))
            low, high = {
                "/pcm": (3200, 160000),
                "/media": (1, MAX_MEDIA),
                "/url": (2, 20000),
            }.get(self.path, (1, 0))
            if not low <= n <= high or (self.path == "/pcm" and n % 2):
                return self.reply(400)
            lang = self.headers.get("Language", "")
            vad = self.headers.get("Vad", "")
            validate(engine, lang, vad)
            self.connection.settimeout(8)
            pcm = self.rfile.read(n)
            if len(pcm) != n:
                return self.reply(400)
            if not LOADER.ready(engine):
                LOADER.request(engine)
                return self.reply(503, message=LOADER.info["text"], model=LOADER.info)
            start = time.monotonic()
            if self.path != "/pcm":
                try:
                    media = self.path == "/media"
                    pcm = decode(["-i", "pipe:0"], pcm) if media else decode_url(pcm)
                except (subprocess.SubprocessError, ValueError, KeyError, TypeError):
                    # The player tries another source, then records during playback.
                    return self.reply(422)
                if len(pcm) < 3200:
                    # FFmpeg can succeed on damaged data without producing any sound.
                    return self.reply(422)
            rows = MODEL_THREAD.submit(recognize, pcm, engine, lang, vad).result()
        except ValueError:
            return self.reply(400)
        except Exception:
            import traceback

            traceback.print_exc()
            return self.reply(500)
        seconds = time.monotonic() - start
        speed = len(pcm) / 32000 / max(seconds, 0.001)
        print(f"\rРаспознавание · ×{speed:.1f} от скорости видео".ljust(60), end="", flush=True)
        self.reply(200, rows=rows, seconds=seconds)


def share_key(key):
    """Give the key to the unpacked extension. Web pages cannot read its files."""
    for target in ("chromium", "firefox"):
        folder = ROOT / "dist" / target
        if folder.is_dir():
            (folder / "key.json").write_text(json.dumps({"key": key}))


def main():
    global CPU_ONLY
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm", choices=[*MODELS, "none"], help="model to prepare at startup")
    parser.add_argument("--cpu", action="store_true", help="do not use the graphics card")
    args = parser.parse_args()
    CPU_ONLY = args.cpu
    path = ROOT / ".key"
    if not path.exists():
        path.touch(mode=0o600, exist_ok=False)
        path.write_text(secrets.token_urlsafe(24))
    key = path.read_text().strip()
    if not key:
        raise RuntimeError("Empty pairing key")
    try:
        server = Server((HOST, PORT), Handler)
    except OSError:
        print(
            f"Порт {PORT} занят. Скорее всего, Speaker Live уже запущен в другом окне.\n"
            "Пользуйтесь им или закройте то окно и запустите снова.",
            flush=True,
        )
        return 1
    with server:
        server.key = key
        share_key(key)
        saved = ROOT / ".model"
        last = saved.read_text().strip() if saved.exists() else ""
        engine = args.warm or (last if last in MODELS else "cohere")
        print(
            f"\nSpeaker Live запущен · {HOST}:{PORT}\n"
            f"Расширение для Chrome и Edge: {ROOT / 'dist' / 'chromium'}\n"
            f"Расширение для Firefox: {ROOT / 'dist' / 'firefox' / 'manifest.json'}\n"
            f"Ключ подставляется сам. Если расширение его попросит: {key}\n"
            "Остановить: Ctrl+C\n",
            flush=True,
        )
        if engine != "none":
            LOADER.request(engine)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
    # Do not wait for an unfinished download or decode.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())

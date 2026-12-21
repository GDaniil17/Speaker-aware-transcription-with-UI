"""Minimal HTTP API: upload a recording, get a speaker-labelled transcript back.

Run with `transcribe-api`. Settings come from the environment:

- API_TOKEN: required bearer token. Without it the server refuses to start unless
  ALLOW_UNAUTHENTICATED=1 (for local testing only).
- HF_TOKEN: Hugging Face token for the first download of the diarization model.
- GPUS: NVIDIA cards to use, e.g. "0,1,2,3"; "auto" (default) = every card
  `nvidia-smi` lists; "none" = run in this process on whatever device the app
  picks (CPU or Apple GPU), one request at a time.
- WORKERS_PER_GPU: transcription processes per card (default 2). Each holds its
  own copy of the models (about 3 GB of GPU memory) and runs one request at a time.
- GIGAAM_BATCH: speech pieces per GPU call for GigaAM (default 16, the fastest
  setting measured on a T4).
- DEFAULT_ENGINE / DEFAULT_MODEL / DEFAULT_CHANNELS: what a request gets when it
  names none (gigaam / gigaam-multilingual-v2-rnnt / mix).
- WARMUP: "0" skips loading the models at startup (each worker then loads them
  on its first request).
- MAX_UPLOAD_MB: largest accepted upload, 1024 by default.
- HOST / PORT: where `transcribe-api` listens, 0.0.0.0:8000 by default.

Each worker process is pinned to one card and loads the models once, at startup
(the first worker first, so the models download only once). Requests wait for a
free worker. Swagger UI at /docs is served from files inside the package, so it
works without internet.
"""

from __future__ import annotations

import asyncio
import hmac
import multiprocessing
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from speaker_transcribe.catalog import ENGINES, gigaam_languages
from speaker_transcribe.export import export
from speaker_transcribe.transcript import TranscriptSegment

DEFAULT_ENGINE = os.getenv("DEFAULT_ENGINE", "gigaam")
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gigaam-multilingual-v2-rnnt")
DEFAULT_CHANNELS = os.getenv("DEFAULT_CHANNELS", "mix")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "1024")) * 1024 * 1024
STATIC_DIR = Path(__file__).parent / "static"


def _api_token() -> str | None:
    token = os.getenv("API_TOKEN") or None
    if token is None and os.getenv("ALLOW_UNAUTHENTICATED") != "1":
        raise RuntimeError(
            "Set API_TOKEN to a long random secret (clients send it as "
            "'Authorization: Bearer <token>'), or ALLOW_UNAUTHENTICATED=1 for local tests."
        )
    return token


_bearer = HTTPBearer(auto_error=False, description="The server's API_TOKEN")


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)] = None,
) -> None:
    token = _api_token()
    if token is None:
        return
    supplied = credentials.credentials if credentials else ""
    if not hmac.compare_digest(supplied.encode(), token.encode()):
        raise HTTPException(401, "Missing or wrong bearer token", {"WWW-Authenticate": "Bearer"})


# --- Worker processes ---------------------------------------------------------------


def _gpu_ids() -> list[str]:
    """Cards from GPUS: an explicit list, every card nvidia-smi lists, or none."""
    value = os.getenv("GPUS", "auto").strip().lower()
    if value in ("", "none", "cpu"):
        return []
    if value != "auto":
        return [g.strip() for g in value.split(",") if g.strip()]
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [str(i) for i, line in enumerate(listed.stdout.splitlines()) if line.startswith("GPU")]


def _pin_to_gpu(gpu: str) -> None:
    """Worker initializer: see one card only (before anything starts CUDA)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ.setdefault("MPLBACKEND", "Agg")


def _run(kwargs: dict) -> tuple[list[dict], float]:
    """Run one transcription; models stay loaded in this process between calls."""
    from speaker_transcribe.config import Settings
    from speaker_transcribe.pipeline import run_pipeline

    started = time.monotonic()
    segments = run_pipeline(Settings(**kwargs))
    return [
        {k: v for k, v in vars(s).items() if k != "words"} for s in segments
    ], time.monotonic() - started


def _warm_up(kwargs: dict) -> str:
    """Load (and on first use download) the models with 3 s of quiet noise."""
    import wave

    import numpy as np

    with tempfile.TemporaryDirectory(prefix="warmup_") as tmp:
        path = Path(tmp) / "warmup.wav"
        noise = np.random.default_rng(0).normal(0, 300, 48_000).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16_000)
            wf.writeframes(noise.tobytes())
        _run({**kwargs, "input_path": str(path)})
    return os.environ.get("CUDA_VISIBLE_DEVICES", "default device")


@dataclass
class _Slot:
    """One worker: a single-process pool pinned to a card, or this process."""

    gpu: str | None
    executor: ProcessPoolExecutor | None = field(default=None, repr=False)

    def start(self) -> None:
        if self.gpu is not None:
            self.executor = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),  # CUDA needs a fresh process
                initializer=_pin_to_gpu,
                initargs=(self.gpu,),
            )

    async def call(self, fn, *args):
        if self.executor is None:
            return await run_in_threadpool(fn, *args)
        return await asyncio.wrap_future(self.executor.submit(fn, *args))

    def stop(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)


class _Pool:
    def __init__(self) -> None:
        self.slots: list[_Slot] = []
        self.free: asyncio.Queue[_Slot] = asyncio.Queue()
        self.ready = 0

    async def start(self) -> None:
        self.free, self.ready = asyncio.Queue(), 0
        gpus = _gpu_ids()
        per_gpu = max(1, int(os.getenv("WORKERS_PER_GPU", "2")))
        self.slots = [_Slot(gpu) for gpu in gpus for _ in range(per_gpu)] or [_Slot(None)]
        for slot in self.slots:
            slot.start()
        if os.getenv("WARMUP", "1") == "0":  # models load on each worker's first request
            for slot in self.slots:
                self.ready += 1
                self.free.put_nowait(slot)
            return
        self.warming = asyncio.create_task(self._warm_all())

    async def _warm_all(self) -> None:
        warm = _base_kwargs(DEFAULT_ENGINE, DEFAULT_MODEL, None, _diarization_ready(), 1, 5)
        first, *rest = self.slots
        await self._warm(first, warm)  # downloads, if any, happen once
        await asyncio.gather(*(self._warm(slot, warm) for slot in rest))

    async def _warm(self, slot: _Slot, kwargs: dict) -> None:
        try:
            where = await slot.call(_warm_up, kwargs)
            print(f"Worker ready on GPU {where}.", flush=True)
        except Exception as exc:  # serve anyway: the request will report the problem
            print(f"Warm-up failed on GPU {slot.gpu}: {exc}", flush=True)
        self.ready += 1
        self.free.put_nowait(slot)

    def restart(self, slot: _Slot) -> None:
        slot.stop()
        slot.start()

    def stop(self) -> None:
        for slot in self.slots:
            slot.stop()


_pool = _Pool()


@asynccontextmanager
async def _lifespan(_app):
    _api_token()  # fail at startup, not on the first request
    await _pool.start()
    yield
    _pool.stop()


# --- App ------------------------------------------------------------------------------

app = FastAPI(
    title="Speaker-aware transcription",
    version="1",
    lifespan=_lifespan,
    docs_url=None,
    redoc_url=None,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/docs", include_in_schema=False)
def docs():
    """Swagger UI from local files: no CDN, works offline."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} – API",
        swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui/swagger-ui.css",
        swagger_favicon_url="/static/swagger-ui/favicon-32x32.png",
    )


@app.get("/health")
def health() -> dict:
    """Liveness and worker status (no authentication)."""
    total = len(_pool.slots)
    return {
        "status": "ok" if _pool.ready == total else "warming up",
        "workers": total,
        "workers_ready": _pool.ready,
        "workers_busy": _pool.ready - _pool.free.qsize(),
        "gpus": sorted({s.gpu for s in _pool.slots if s.gpu is not None}),
        "default_engine": DEFAULT_ENGINE,
        "default_model": DEFAULT_MODEL,
    }


def _diarization_ready() -> bool:
    if os.getenv("HF_TOKEN"):
        return True
    from speaker_transcribe.config import Settings
    from speaker_transcribe.hub import local_repo_snapshot

    return local_repo_snapshot(Settings.diarization_model) is not None


def _base_kwargs(engine, model, language, diarize, min_speakers, max_speakers) -> dict:
    return {
        "engine": engine,
        "whisper_model": model,
        "language": language,
        "diarize": diarize,
        "min_speakers": min_speakers,
        "max_speakers": max_speakers,
        "gigaam_batch": int(os.getenv("GIGAAM_BATCH", "16")),
        "stall_timeout": 0,  # stay in the worker so its loaded models are reused
    }


def _settings(engine, model, language, diarize, min_speakers, max_speakers, path, channels):
    """Validate a request and return the worker's Settings arguments."""
    if engine not in ENGINES:
        raise HTTPException(400, f"Unknown engine {engine!r}; choose from {sorted(ENGINES)}")
    spec = ENGINES[engine]
    model = model or (DEFAULT_MODEL if engine == DEFAULT_ENGINE else next(iter(spec.models)))
    if engine != "whisper" and model not in spec.models:
        raise HTTPException(400, f"Unknown {spec.label} model {model!r}")
    code = None if language == "auto" else language
    languages = gigaam_languages(model) if engine == "gigaam" else spec.languages
    if engine == "canary" and not code:
        raise HTTPException(400, "Canary requires a source language")
    if languages is None:
        code = None  # the engine detects the language itself
    elif code is not None and code not in languages:
        raise HTTPException(400, f"{model} does not support language {code!r}")
    if not 1 <= min_speakers <= max_speakers:
        raise HTTPException(400, "Speaker limits must satisfy 1 <= min_speakers <= max_speakers")
    if diarize and channels != "split" and not _diarization_ready():
        raise HTTPException(503, "Speaker identification needs HF_TOKEN on the server")
    kwargs = _base_kwargs(engine, model, code, diarize, min_speakers, max_speakers)
    return {**kwargs, "input_path": str(path), "channels": channels}


def _save_upload(upload: UploadFile, folder: Path) -> Path:
    path = folder / ("input" + Path(upload.filename or "audio").suffix[:16])
    written = 0
    with path.open("wb") as out:
        while block := upload.file.read(1024 * 1024):
            written += len(block)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"Upload exceeds {MAX_UPLOAD_BYTES // 2**20} MB")
            out.write(block)
    if not written:
        raise HTTPException(400, "Empty upload")
    return path


@app.post("/transcribe", dependencies=[Depends(require_token)])
async def transcribe(
    file: Annotated[UploadFile, File(description="Audio or video file")],
    engine: Annotated[str, Form()] = DEFAULT_ENGINE,
    model: Annotated[str, Form()] = "",
    language: Annotated[str, Form(description="Language code or 'auto'")] = "auto",
    diarize: Annotated[bool, Form()] = True,
    channels: Annotated[
        Literal["mix", "split", "auto"],
        Form(description="Stereo calls: split = one speaker per channel, no diarization"),
    ] = DEFAULT_CHANNELS,
    min_speakers: Annotated[int, Form()] = 1,
    max_speakers: Annotated[int, Form()] = 5,
    response_format: Annotated[Literal["json", "txt", "srt", "vtt"], Form()] = "json",
):
    """Transcribe one upload. Requests wait for a free worker."""
    folder = Path(tempfile.mkdtemp(prefix="api_"))
    try:
        path = await run_in_threadpool(_save_upload, file, folder)
        kwargs = _settings(
            engine, model, language, diarize, min_speakers, max_speakers, path, channels
        )
        slot = await _pool.free.get()
        try:
            rows, seconds = await slot.call(_run, kwargs)
        except BrokenProcessPool as exc:  # the worker died (e.g. a CUDA fault)
            _pool.restart(slot)
            raise HTTPException(500, "The worker stopped; it was restarted, retry") from exc
        finally:
            _pool.free.put_nowait(slot)
    except RuntimeError as exc:
        if str(exc).startswith("ffmpeg failed"):  # not an audio or video file
            raise HTTPException(422, "Could not decode the upload as audio") from exc
        raise HTTPException(500, str(exc)) from exc  # e.g. a failed download, CUDA OOM
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    segments = [TranscriptSegment(**row) for row in rows]
    if response_format != "json":
        media = {"txt": "text/plain", "srt": "application/x-subrip", "vtt": "text/vtt"}
        body = export(segments, response_format, include_speakers=kwargs["diarize"])
        return PlainTextResponse(body, media_type=f"{media[response_format]}; charset=utf-8")
    return {
        "engine": kwargs["engine"],
        "model": kwargs["whisper_model"],
        "language": kwargs["language"] or "auto",
        "processing_seconds": round(seconds, 3),
        "speakers": sorted({s.speaker for s in segments if s.speaker}),
        "segments": rows,
    }


def main() -> None:
    import uvicorn

    _api_token()
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))

"""The recording shown next to the transcript: inline, or served from ./static.

Small files are inlined. Streamlit static serving supports up to 200 MiB.
Larger MP4/WebM files use Streamlit's media endpoint within a memory budget.
For unsupported formats and very large sources we offer a seekable audio proxy.
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from speaker_transcribe.audio import get_ffmpeg
from speaker_transcribe.ui.i18n import tr

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
MEDIA_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"} | VIDEO_EXTS

_MIME_BY_EXT = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
    ".mp4": "video/mp4",
    ".mov": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}

MAX_INLINE_BYTES = 150 * 1024 * 1024
# Streamlit rejects larger app/static files with HTTP 404. Its media endpoint
# supports byte ranges but holds the entire source in RAM, so cap that path too.
MAX_STATIC_PREVIEW_BYTES = 200 * 1024 * 1024
MAX_MANAGED_VIDEO_BYTES = 350 * 1024 * 1024

# Streamlit serves the `static/` folder next to the app's entry script. The
# entry script sets this at start-up (see `ui.app.main`).
STATIC_DIR = Path.cwd() / "static"


def set_static_dir(path: Path) -> None:
    global STATIC_DIR
    STATIC_DIR = path


@dataclass(frozen=True)
class Media:
    """The recording of the last run: uploaded bytes or a local file."""

    kind: str  # "bytes" or "path"
    payload: bytes | str
    name: str
    size: int

    @property
    def ext(self) -> str:
        return Path(self.name).suffix.lower()

    @property
    def mime(self) -> str:
        return _MIME_BY_EXT.get(self.ext, "application/octet-stream")

    @property
    def is_video(self) -> bool:
        return self.ext in VIDEO_EXTS


def clear_static_previews(keep: str = "") -> None:
    """Drop served preview files so the static dir doesn't grow.

    Files of the same media as `keep` (e.g. its audio-only copy) stay.
    """
    if not STATIC_DIR.is_dir():
        return
    keep_stem = keep.split(".", 1)[0]
    for f in STATIC_DIR.glob("preview_*"):
        if not keep or f.name.split(".", 1)[0] != keep_stem:
            f.unlink(missing_ok=True)


@st.cache_resource
def clear_static_previews_once() -> bool:
    """Clear old previews once per server start.

    Streamlit re-runs the script on every interaction; clearing each time made
    every click rewrite the media preview (and redo its MP3 copy).
    """
    clear_static_previews()
    return True


def _preview_key(media: Media) -> str:
    """Content-keyed id for the media's preview files."""
    if media.kind == "bytes":
        return hashlib.sha256(media.payload).hexdigest()[:24]
    else:
        p = Path(media.payload)
        stat = p.stat()
        ident = f"{p.resolve()}:{stat.st_size}:{int(stat.st_mtime)}"
    return hashlib.sha1(ident.encode()).hexdigest()[:16]


def _static_media_url(media: Media) -> str | None:
    """Expose the media under ./static and return its `app/static/...` URL.

    Uploads are written out; local paths are hard-linked (else copied). Idempotent
    via a content-keyed filename. Returns None on failure.
    """
    try:
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        target = STATIC_DIR / f"preview_{_preview_key(media)}{media.ext or '.bin'}"
        if not target.exists():
            if media.kind == "bytes":
                target.write_bytes(media.payload)
            else:
                try:
                    os.link(media.payload, target)
                except OSError:
                    shutil.copy2(media.payload, target)
        return f"app/static/{target.name}"
    except OSError:
        return None


@st.cache_resource
def static_serving_works() -> bool:
    """Whether the running server really serves ./static at app/static/.

    `server.enableStaticServing` is applied once, at server start, but
    st.get_option() reflects later edits to .streamlit/config.toml. A server
    started before the option was on answers app/static/... with the app's HTML
    page, which leaves the player empty, so ask the server itself.
    """
    if not st.get_option("server.enableStaticServing"):
        return False
    probe = STATIC_DIR / "preview_probe.txt"
    base = (st.get_option("server.baseUrlPath") or "").strip("/")
    url = f"http://127.0.0.1:{st.get_option('server.port')}/{base + '/' if base else ''}"
    try:
        STATIC_DIR.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok")
        with urllib.request.urlopen(f"{url}app/static/{probe.name}", timeout=3) as resp:
            return resp.read(16) == b"ok"
    except OSError:
        # Bound to an address other than localhost: trust the option.
        return True
    finally:
        probe.unlink(missing_ok=True)


@st.cache_resource
def _mp3_jobs() -> dict:
    """MP3 previews being encoded, shared across reruns and sessions."""
    return {"lock": threading.Lock(), "running": set(), "discarded": set()}


def _encode_mp3(source: Path | bytes, ext: str, target: Path) -> None:
    """Encode the audio track to `target` (written whole, then renamed)."""
    part = target.with_name(target.name.replace(".mp3", ".part.mp3"))
    try:
        with tempfile.TemporaryDirectory(prefix="preview_") as tmp:
            if isinstance(source, bytes):
                src_path = Path(tmp) / f"in{ext}"
                src_path.write_bytes(source)
            else:
                src_path = source
            cmd = [
                get_ffmpeg(),
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(src_path),
                "-vn",
                "-ac",
                "1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(part),
            ]
            if subprocess.run(cmd, capture_output=True).returncode == 0:
                part.replace(target)
    except (OSError, RuntimeError):
        pass
    finally:
        part.unlink(missing_ok=True)


def _copy_audio(source: Path, target: Path) -> bool:
    """Remux AAC into an audio-only MP4, preserving timestamps without re-encoding."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        part = Path(tmp) / "audio.mp4"
        try:
            cmd = [
                get_ffmpeg(),
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(part),
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
            if not part.stat().st_size:
                return False
            part.replace(target)
            return True
        except (OSError, RuntimeError, subprocess.SubprocessError):
            return False


def audio_fallback_urls(media: Media) -> tuple[str | None, str | None]:
    """Return a fast MKV audio copy if available and a compatible MP3 backup."""
    if not static_serving_works():
        return None, None
    try:
        key = _preview_key(media)
        target = STATIC_DIR / f"preview_{key}.mp3"
        url = f"app/static/{target.name}"
        if target.is_file() and target.stat().st_size:
            return None, url
        quick = None
        if media.ext == ".mkv" and media.kind == "path":
            audio = target.with_suffix(".audio.mp4")
            if (
                audio.exists() or _copy_audio(Path(media.payload), audio)
            ) and audio.stat().st_size <= MAX_STATIC_PREVIEW_BYTES:
                quick = f"app/static/{audio.name}"
        source = Path(media.payload) if media.kind == "path" else media.payload
    except OSError:
        return None, None

    jobs = _mp3_jobs()
    with jobs["lock"]:
        if key in jobs["running"]:
            return quick, url
        jobs["running"].add(key)

    def work() -> None:
        try:
            STATIC_DIR.mkdir(parents=True, exist_ok=True)
            _encode_mp3(source, media.ext, target)
        finally:
            with jobs["lock"]:
                jobs["running"].discard(key)
                if key in jobs["discarded"]:
                    jobs["discarded"].remove(key)
                    target.unlink(missing_ok=True)

    threading.Thread(target=work, name=f"mp3-preview-{key}", daemon=True).start()
    return quick, url


def managed_video(media: Media) -> bool:
    return media.ext in {".mp4", ".m4v", ".webm"} and (
        MAX_STATIC_PREVIEW_BYTES < media.size <= MAX_MANAGED_VIDEO_BYTES
    )


def discard_previews(media: Media | None) -> None:
    if media:
        key = _preview_key(media)
        jobs = _mp3_jobs()
        with jobs["lock"]:
            if key in jobs["running"]:
                jobs["discarded"].add(key)
            for f in STATIC_DIR.glob(f"preview_{key}.*"):
                f.unlink(missing_ok=True)


def player_src(media: Media) -> str | None:
    """`data:` URI when small enough to inline, else an `app/static/...` URL."""
    if managed_video(media) and st.runtime.exists():
        url = st.runtime.get_instance().media_file_mgr.add(
            media.payload, media.mime, "recording-player"
        )
        return url.lstrip("/")
    if media.size > 12 * 1024 * 1024 and static_serving_works():
        if media.size > MAX_STATIC_PREVIEW_BYTES:
            # Very large video and lossless files get a seekable audio proxy.
            key = _preview_key(media)
            target = STATIC_DIR / f"preview_{key}.mp3"
            if media.ext == ".mkv" and media.kind == "path" and not target.exists():
                quick = target.with_suffix(".audio.mp4")
                if (
                    quick.exists() or _copy_audio(Path(media.payload), quick)
                ) and quick.stat().st_size <= MAX_STATIC_PREVIEW_BYTES:
                    return f"app/static/{quick.name}"
            if not target.exists():
                source = Path(media.payload) if media.kind == "path" else media.payload
                _encode_mp3(source, media.ext, target)
            if target.exists() and target.stat().st_size <= MAX_STATIC_PREVIEW_BYTES:
                return f"app/static/{target.name}"
            return None
        return _static_media_url(media)
    if media.size <= MAX_INLINE_BYTES:
        try:
            data = media.payload if media.kind == "bytes" else Path(media.payload).read_bytes()
        except OSError:
            data = None
        if data is not None:
            return f"data:{media.mime};base64,{base64.b64encode(data).decode('ascii')}"
    if media.size > MAX_STATIC_PREVIEW_BYTES:
        return None
    if not static_serving_works():
        # app/static/... would answer with the app's HTML page, not the media.
        st.warning(
            tr(
                "No preview for media over 150 MB: this server doesn't serve static files. "
                "Restart the app so it picks up enableStaticServing from .streamlit/config.toml."
            )
        )
        return None
    return _static_media_url(media)

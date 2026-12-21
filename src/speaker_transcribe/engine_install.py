"""Install a selected engine into the project's existing virtual environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from speaker_transcribe.catalog import ENGINES, SPEECH_REPOS
from speaker_transcribe.runtime import engine_available

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_INSTALL_LOCK = threading.Lock()


def engine_install_extra(engine: str) -> str:
    """The project extra needed for an optional engine, if any."""
    return ENGINES[engine].install_extra


# Qwen3-ASR needs Transformers 4.x and Cohere 5.x, so only one of them can be
# installed at a time. A sync that names neither resolves to Cohere's side and
# would break an installed Qwen3-ASR, so every other install keeps the current one.
EXCLUSIVE_ENGINES = ("qwen3-asr", "cohere")


def installed_exclusive_engine() -> str | None:
    """Which of Qwen3-ASR and Cohere is installed now, if any."""
    return next((engine for engine in EXCLUSIVE_ENGINES if engine_available(engine)), None)


def replaced_engine(engine: str) -> str | None:
    """The installed engine that installing `engine` would remove."""
    if engine not in EXCLUSIVE_ENGINES:
        return None
    installed = installed_exclusive_engine()
    return installed if installed not in (None, engine) else None


def _sync_args(engine: str) -> list[str]:
    extras = [engine_install_extra(engine)]
    if engine not in EXCLUSIVE_ENGINES:
        kept = installed_exclusive_engine()
        extras.append(engine_install_extra(kept) if kept else "")
    args = ["sync", "--inexact"]
    for extra in dict.fromkeys(e for e in extras if e):
        args += ["--extra", extra]
    return args


def engine_install_hint(engine: str) -> str:
    """The terminal command that installs `engine`'s optional dependencies."""
    if engine in SPEECH_REPOS:
        return "python -m speaker_transcribe.speech_env"
    if engine not in ENGINES or engine == "whisper":
        return ""
    return " ".join(["uv", *_sync_args(engine)])


def install_command(engine: str, project_root: Path = PROJECT_ROOT) -> list[str] | None:
    """Return a project-scoped install command, or None outside its uv venv."""
    if engine not in SPEECH_REPOS and (engine not in ENGINES or engine == "whisper"):
        return None
    if Path(sys.prefix).resolve() != (project_root / ".venv").resolve():
        return None
    uv = shutil.which("uv")
    if not uv:
        return None
    if engine in SPEECH_REPOS:
        return [sys.executable, "-m", "speaker_transcribe.speech_env"]
    return [uv, *_sync_args(engine)]


def install_engine(engine: str, on_line: Callable[[str], None]) -> None:
    """Run the allowlisted installer and stream its output to the UI."""
    command = install_command(engine)
    if command is None:
        raise RuntimeError("Run the app from the project's .venv with uv available.")
    if not _INSTALL_LOCK.acquire(blocking=False):
        raise RuntimeError("Another engine installation is already running.")
    try:
        env = os.environ.copy()
        env.update(UV_NO_PROGRESS="1", NO_COLOR="1")
        recent: list[str] = []
        with subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                message = line.strip()
                if message:
                    recent.append(message)
                    recent = recent[-8:]
                    on_line(message)
            code = process.wait()
        if code:
            details = recent[-1] if recent else f"exit code {code}"
            raise RuntimeError(details)
    finally:
        _INSTALL_LOCK.release()

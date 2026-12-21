"""Install the optional Transformers 5 runtime without replacing Qwen's Transformers 4."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / ".venv-speech"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PACKAGES = ["transformers==5.27.1", "torch>=2.6", "soundfile", "scipy", "mistral-common[audio]"]


def ready():
    return PYTHON.is_file() and any(
        ENV.glob(
            ("Lib" if os.name == "nt" else "lib/python*")
            + "/site-packages/transformers/models/nemotron3_diarization/__init__.py"
        )
    )


def install():
    if not (ROOT / "pyproject.toml").is_file() or ENV.is_symlink():
        raise RuntimeError("Run from the project checkout")
    if not PYTHON.exists():
        subprocess.run(["uv", "venv", "--python", sys.executable, str(ENV)], check=True)
    subprocess.run(["uv", "pip", "install", "--python", str(PYTHON), *PACKAGES], check=True)


if __name__ == "__main__":
    install()

"""Official GigaAM PyTorch checkpoints (v4 and Multilingual-v2).

Both generations share the same SDK, dual-head layout and download location, so
they share the optimized v4 path in `engines.gigaam`. They are cached separately
from the older ONNX models.
"""

from __future__ import annotations

import os
import time
import urllib.request
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from speaker_transcribe.engines.common import ProgressBarFn

BASE_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
MODEL_FILES = {
    "gigaam-v4-rnnt": [
        "v4_rnnt.ckpt",
        "v4_rnnt_raw_tokenizer.model",
        "v4_rnnt_e2e_tokenizer.model",
    ],
    "gigaam-v4-ctc": ["v4_ctc.ckpt"],
    "gigaam-multilingual-v2-rnnt": [
        "multilingual_v2_rnnt.ckpt",
        "multilingual_v2_rnnt_raw_tokenizer.model",
        "multilingual_v2_rnnt_e2e_tokenizer.model",
    ],
}


def sdk_name(model: str) -> str:
    """The pinned SDK's name: gigaam-multilingual-v2-rnnt -> multilingual_v2_rnnt."""
    return model.removeprefix("gigaam-").replace("-", "_")


def cache_dir() -> Path:
    from huggingface_hub.constants import HF_HOME

    return Path(os.getenv("GIGAAM_CACHE_DIR", str(Path(HF_HOME) / "gigaam")))


def model_is_cached(model: str) -> bool:
    return all((cache_dir() / name).is_file() for name in MODEL_FILES[model])


@cache
def _file_size(name: str) -> int:
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if HF_HUB_OFFLINE:
        raise OSError("Offline mode: GigaAM download size is unavailable")
    request = urllib.request.Request(f"{BASE_URL}/{name}", method="HEAD")
    with urllib.request.urlopen(request, timeout=15) as response:
        return int(response.headers["Content-Length"])


def download_size(model: str) -> int | None:
    try:
        return sum(
            _file_size(name) for name in MODEL_FILES[model] if not (cache_dir() / name).is_file()
        )
    except (OSError, ValueError, TypeError):
        return None


def download_model(model: str, on_progress: ProgressBarFn | None = None) -> None:
    """Download atomically; interrupted files never appear as cached models."""
    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    files = MODEL_FILES[model]
    for index, name in enumerate(files):
        target = root / name
        if target.is_file():
            continue
        from huggingface_hub.constants import HF_HUB_OFFLINE

        if HF_HUB_OFFLINE:
            raise RuntimeError(f"Offline mode: GigaAM file is not cached: {name}")
        # Each caller owns its temporary file, including concurrent UI sessions.
        with NamedTemporaryFile(dir=root, prefix=name + ".", suffix=".partial", delete=False) as f:
            partial = Path(f.name)
        started = time.monotonic()
        try:
            with (
                urllib.request.urlopen(f"{BASE_URL}/{name}", timeout=60) as source,
                partial.open("wb") as dest,
            ):
                total = int(source.headers.get("Content-Length", 0))
                received = 0
                while block := source.read(1024 * 1024):
                    dest.write(block)
                    received += len(block)
                    if on_progress:
                        fraction = min(received / total, 1.0) if total else 0.0
                        elapsed = time.monotonic() - started
                        eta = elapsed * (total - received) / received if total else None
                        on_progress(
                            f"Downloading model ({name}, {received / 1e6:.1f} MB)",
                            (index + fraction) / len(files),
                            eta,
                        )
                if total and received != total:
                    raise OSError(f"Incomplete download: {name} ({received}/{total} bytes)")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    if on_progress:
        on_progress("Downloading model", 1.0, 0.0)

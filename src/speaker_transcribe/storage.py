"""Disk inventory. Only known Studio caches, never libraries or arbitrary HF repos."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from speaker_transcribe import gigaam_v4
from speaker_transcribe.catalog import DIARIZATION_MODEL, ENGINES, PARAKEET_REPOS, SPEECH_REPOS
from speaker_transcribe.model_downloads import model_repos, run_cache_cleanup


@dataclass(frozen=True)
class Entry:
    category: str
    name: str
    root: Path
    files: tuple[tuple[Path, int, int, int], ...]  # relative path, bytes, inode, modification time

    @property
    def size(self) -> int:
        return sum(f[1] for f in self.files)


def _repos() -> set[str]:
    repos = {DIARIZATION_MODEL, *PARAKEET_REPOS.values(), *SPEECH_REPOS.values()}
    for key, engine in ENGINES.items():
        for model in engine.models:
            for backend in ("mlx", "faster-whisper") if key == "whisper" else ("auto",):
                repos.update(repo for repo, _ in model_repos(key, model, backend))
    return repos


def inventory(previews: Path) -> list[Entry]:
    from huggingface_hub.constants import HF_HUB_CACHE

    groups = defaultdict(list)

    def add(category, name, root, path):
        if root.is_symlink() or (
            path.is_symlink() and "snapshots" not in path.relative_to(root).parts
        ):
            return
        try:
            info = path.lstat()
        except FileNotFoundError:
            return
        groups[category, name, root].append(
            (
                path.relative_to(root),
                0 if path.is_symlink() else info.st_size,
                info.st_ino,
                info.st_mtime_ns,
            )
        )

    for repo in sorted(_repos()):
        root = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
        if root.is_symlink() or not root.is_dir():
            continue
        for parent, dirs, names in os.walk(root, followlinks=False):
            if Path(parent) == root:
                dirs[:] = [d for d in dirs if d in {"refs", "blobs", "snapshots", ".no_exist"}]
                continue
            for name in names:
                path = Path(parent) / name
                category = "Incomplete downloads" if name.endswith(".incomplete") else "Model cache"
                add(category, repo, root, path)

    root = gigaam_v4.cache_dir()
    if root.is_dir() and not root.is_symlink():
        for path in root.iterdir():
            if not path.is_file() or path.is_symlink():
                continue
            for model, files in gigaam_v4.MODEL_FILES.items():
                if path.name in files:
                    add("Model cache", model, root, path)
                elif any(
                    path.name.startswith(f + ".") and path.suffix == ".partial" for f in files
                ):
                    add("Incomplete downloads", model, root, path)
    vad = Path.home() / ".cache" / "gigaam" / "vad.ckpt"
    if vad.is_file():
        add("Model cache", "GigaAM VAD", vad.parent, vad)
    if previews.is_dir() and not previews.is_symlink():
        for path in previews.iterdir():
            if (
                re.fullmatch(r"preview_(?:[a-f0-9]{16}|[a-f0-9]{24})\.[a-zA-Z0-9]+", path.name)
                and path.is_file()
            ):
                add("Preview cache", "Audio and video previews", previews, path)

    return sorted(
        (Entry(*key, tuple(sorted(files))) for key, files in groups.items()), key=lambda e: -e.size
    )


def remove(selected: list[Entry], previews: Path) -> None:
    def cleanup():
        current = set(inventory(previews))
        if not set(selected).issubset(current):
            raise RuntimeError("Cache changed. Reopen storage.")
        for entry in selected:
            parents = set()
            for relative, *_ in entry.files:
                path = entry.root / relative
                if (
                    path.parent.resolve() != entry.root.resolve() / relative.parent
                    or entry.root.is_symlink()
                ):
                    raise RuntimeError("Cache changed. Reopen storage.")
                path.unlink()
                if len(relative.parts) > 1:
                    parents.update(entry.root / p for p in relative.parents if p.parts)
            for parent in sorted(parents, key=lambda p: -len(p.parts)):
                if parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()

    run_cache_cleanup(cleanup)

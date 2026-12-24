"""Cache checks and explicit downloads for selectable ASR models."""

from __future__ import annotations

from speaker_engine.catalog import (
    COHERE_FILES,
    COHERE_MODELS,
    mlx_repo_for,
    whisper_repo_for,
)
from speaker_engine.hub import (
    repo_files_cached,
    repo_in_cache,
)


def model_repos(
    engine: str, model: str, backend: str = "auto"
) -> list[tuple[str, list[str] | None]]:
    """All Hugging Face snapshots needed by the selected ASR model."""
    from speaker_engine.catalog import SPEECH_REPOS

    if engine in SPEECH_REPOS:
        files = ["config.json", "processor_config.json", "model.safetensors"]
        return [(SPEECH_REPOS[engine], files)]
    if engine == "whisper":
        repo = mlx_repo_for(model) if backend == "mlx" else whisper_repo_for(model, backend)
        return [(repo, None)] if repo else []
    if engine == "cohere":
        if model not in COHERE_MODELS:
            raise ValueError(f"Unknown Cohere model: {model}")
        return [(f"CohereLabs/{model}", COHERE_FILES)]
    raise ValueError(f"Unknown engine: {engine}")


def model_is_cached(engine: str, model: str, backend: str = "auto") -> bool:
    """Check the selected model and its known auxiliary snapshots without network I/O."""
    repos = model_repos(engine, model, backend)
    return bool(repos) and all(
        repo_files_cached(repo, patterns) if patterns else repo_in_cache(repo)
        for repo, patterns in repos
    )

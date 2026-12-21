"""Which engine and model to use for a language on given hardware.

The data behind the Studio's model guide. A pick names the best engine for a
language on CPU, an Apple Silicon Mac or an NVIDIA GPU, with the reason and the
source of that reason: measured in this project or reported by the model's
authors. Speeds are measured, never guessed; hardware without a measurement
shows none.
"""

from __future__ import annotations

from dataclasses import dataclass

from speaker_transcribe.catalog import (
    COHERE_LANGUAGES,
    GIGAAM_MULTILINGUAL_V2_LANGUAGES,
    PARAKEET_LANGUAGES,
    PARAKEET_MODEL,
    QWEN3_ASR_MODEL,
    SENSEVOICE_MODEL,
)

PROFILES = ("cpu", "mlx", "cuda")


@dataclass(frozen=True)
class Pick:
    engine: str
    model: str
    why: str  # English; the UI translates it


@dataclass(frozen=True)
class LanguageGroup:
    name: str  # English; the UI translates it
    codes: tuple[str, ...]
    picks: dict[str, tuple[Pick, ...]]  # profile -> best first

    def for_profile(self, profile: str) -> tuple[Pick, ...]:
        return self.picks.get(profile) or self.picks["cpu"]


# Audio seconds per second of processing (× real time), measured on an Apple
# M4 Pro (8 performance cores, 24 GB). "cpu" is its CPU, "mlx" its GPU. Other
# CPUs, especially laptops with four cores, can be several times slower.
# Sources: docs/gigaam-v4-performance.md, docs/gigaam-multilingual-v2-performance.md,
# docs/asr-cpu-mac-performance.ru.md and the Japanese anime benchmark (README).
SPEED: dict[tuple[str, str], dict[str, float]] = {
    ("gigaam", "gigaam-v4-rnnt"): {"cpu": 130, "mlx": 182},
    ("gigaam", "gigaam-multilingual-v2-rnnt"): {"cpu": 59, "mlx": 100},
    ("parakeet", PARAKEET_MODEL): {"cpu": 30, "mlx": 30},
    ("cohere", "cohere-transcribe-2.0"): {"cpu": 7, "mlx": 23},
    ("cohere", "cohere-transcribe-2.0-nano"): {"mlx": 56},
    ("qwen3-asr", QWEN3_ASR_MODEL): {"mlx": 8.6},
    ("whisper", "large-v3-turbo"): {"cpu": 5, "mlx": 9},
}

# Approximate one-time download, GB (measured from the model repositories).
DOWNLOAD_GB: dict[tuple[str, str], float] = {
    ("gigaam", "gigaam-v4-rnnt"): 0.49,
    ("gigaam", "gigaam-v4-ctc"): 0.475,
    ("canary", "canary-1b-v2"): 3.92,
    ("voxtral", "Voxtral-Mini-4B-Realtime-2602"): 8.87,
    ("pyannote", "speaker-diarization-community-1"): 0.034,
    ("nemotron", "Nemotron-3-Diarization"): 0.397,
    ("whisper", "tiny"): 0.076,
    ("whisper", "base"): 0.145,
    ("whisper", "small"): 0.485,
    ("whisper", "medium"): 1.53,
    ("whisper", "large-v3"): 3.1,
    ("whisper", "turbo"): 1.6,
    ("whisper", "distil-large-v3"): 1.52,
    ("whisper", "distil-large-v3.5"): 1.52,
    ("whisper", "distil-medium.en"): 0.79,
    ("whisper", "distil-small.en"): 0.335,
    ("gigaam", "gigaam-multilingual-v2-rnnt"): 1.6,
    ("parakeet", PARAKEET_MODEL): 0.67,
    ("cohere", "cohere-transcribe-2.0"): 4.0,
    ("cohere", "cohere-transcribe-2.0-nano"): 0.9,
    ("qwen3-asr", QWEN3_ASR_MODEL): 6.54,
    ("whisper", "large-v3-turbo"): 1.6,
    ("sensevoice", SENSEVOICE_MODEL): 0.946,
}


# Sampled macOS physical footprint (GiB), one MPS worker on M4 Pro.
# FLEURS short clips for ASR, full AMI meetings for diarization.
M4_PEAK_GIB = {
    "gigaam-v4-rnnt": 3.87,
    "canary-1b-v2": 4.92,
    "Voxtral-Mini-4B-Realtime-2602": 9.62,
    "Nemotron-3-Diarization": 3.68,
}


def estimated_bytes(engine: str, model: str, backend: str = "auto") -> int | None:
    name = model.split("/")[-1]
    if engine == "gigaam" and name.startswith(("gigaam-v2-", "gigaam-v3-")):
        return 230_000_000
    if engine == "parakeet" and backend in ("mlx", "nemo", "cuda"):
        return 2_510_000_000 if backend == "mlx" else 5_730_000_000
    gb = DOWNLOAD_GB.get((engine, name))
    return round(gb * 1e9) if gb else None


def speed(pick: Pick, profile: str) -> float | None:
    """Measured × real time for a pick on a profile, or None if not measured."""
    return SPEED.get((pick.engine, pick.model), {}).get(profile)


def minutes_per_hour(times_real_time: float) -> float:
    """Minutes of processing for one hour of audio."""
    return 60 / times_real_time


GIGAAM_V4 = Pick(
    "gigaam",
    "gigaam-v4-rnnt",
    "The most accurate on Russian, with punctuation; the fastest engine here.",
)
GIGAAM_ML = Pick(
    "gigaam",
    "gigaam-multilingual-v2-rnnt",
    "Built for Russian and the languages of the CIS; Whisper is weak on most of them.",
)
COHERE = Pick(
    "cohere",
    "cohere-transcribe-2.0",
    "The most accurate open model on its 14 languages: 4.4 % English WER on the "
    "Open ASR Leaderboard; best on Japanese anime in our test.",
)
COHERE_CPU = Pick(
    "cohere",
    "cohere-transcribe-2.0",
    "The most accurate on its 14 languages; on a CPU still faster than real time.",
)
COHERE_JA = Pick(
    "cohere",
    "cohere-transcribe-2.0",
    "Best on Japanese in our test: 34 % character errors on an anime episode with "
    "music, against 46 % for Whisper.",
)
COHERE_NANO = Pick(
    "cohere",
    "cohere-transcribe-2.0-nano",
    "Twice as fast as Cohere 2.0 and four times smaller, a little less accurate.",
)
PARAKEET = Pick(
    "parakeet",
    PARAKEET_MODEL,
    "Accurate and very fast for 25 European languages; detects the language itself.",
)
PARAKEET_EN = Pick(
    "parakeet",
    PARAKEET_MODEL,
    "Very fast, runs well on a CPU; slightly less accurate than Cohere (6.3 % WER).",
)
QWEN = Pick(
    "qwen3-asr",
    QWEN3_ASR_MODEL,
    "Strong on Chinese and Cantonese; 30 languages. Needs a GPU and 10–18 GB of memory.",
)
SENSEVOICE = Pick(
    "sensevoice",
    SENSEVOICE_MODEL,
    "Chinese, Cantonese, Japanese, Korean and English, fast on a CPU.",
)
WHISPER = Pick(
    "whisper",
    "large-v3-turbo",
    "Multilingual recognition with automatic language detection. For slower CPUs, "
    "small is available in Settings.",
)
WHISPER_MIXED = Pick(
    "whisper",
    "large-v3-turbo",
    "For recordings that mix languages: detects the language itself.",
)

_cohere_eu = tuple(
    c for c in ("de", "es", "fr", "it", "nl", "pl", "pt", "el") if c in COHERE_LANGUAGES
)
_cis = tuple(
    c
    for c in ("kk", "ky", "uz", "be", "ba", "ka", "hy", "tk", "az", "tg", "tt")
    if c in GIGAAM_MULTILINGUAL_V2_LANGUAGES
)
_parakeet_only = tuple(sorted(set(PARAKEET_LANGUAGES) - set(COHERE_LANGUAGES) - {"ru", "en"}))

GROUPS: tuple[LanguageGroup, ...] = (
    LanguageGroup(
        "Russian",
        ("ru",),
        {"cpu": (GIGAAM_V4, WHISPER_MIXED)},
    ),
    LanguageGroup(
        "English",
        ("en",),
        {
            "cpu": (PARAKEET_EN, COHERE_CPU),
            "mlx": (COHERE, PARAKEET_EN),
            "cuda": (COHERE, PARAKEET_EN),
        },
    ),
    LanguageGroup(
        "Japanese",
        ("ja",),
        {"cpu": (COHERE_JA, SENSEVOICE), "mlx": (COHERE_JA, COHERE_NANO)},
    ),
    LanguageGroup(
        "Chinese and Cantonese",
        ("zh", "yue"),
        {"cpu": (SENSEVOICE, WHISPER), "mlx": (QWEN, SENSEVOICE), "cuda": (QWEN, SENSEVOICE)},
    ),
    LanguageGroup(
        "Korean",
        ("ko",),
        {
            "cpu": (SENSEVOICE, COHERE_CPU),
            "mlx": (COHERE, SENSEVOICE),
            "cuda": (COHERE, SENSEVOICE),
        },
    ),
    LanguageGroup(
        "German, French, Spanish, Italian, Dutch, Polish, Portuguese, Greek",
        _cohere_eu,
        {"cpu": (PARAKEET, COHERE_CPU), "mlx": (COHERE, PARAKEET), "cuda": (COHERE, PARAKEET)},
    ),
    LanguageGroup(
        "Arabic and Vietnamese",
        ("ar", "vi"),
        {"cpu": (COHERE_CPU, WHISPER), "mlx": (COHERE, WHISPER), "cuda": (COHERE, WHISPER)},
    ),
    LanguageGroup(
        "Ukrainian, Czech, Swedish and other EU languages",
        _parakeet_only,
        {"cpu": (PARAKEET, WHISPER), "mlx": (PARAKEET, WHISPER)},
    ),
    LanguageGroup(
        "Kazakh, Uzbek, Georgian, Armenian and other CIS languages",
        _cis,
        {"cpu": (GIGAAM_ML, WHISPER), "mlx": (GIGAAM_ML, WHISPER)},
    ),
)

OTHER = LanguageGroup(
    "Other languages, or not sure",
    (),
    {"cpu": (WHISPER,), "mlx": (WHISPER,), "cuda": (WHISPER,)},
)


def group_for(language: str | None) -> LanguageGroup:
    """The language group for a code; unknown or auto-detect falls back to Whisper."""
    for group in GROUPS:
        if language in group.codes:
            return group
    return OTHER


def picks_for(language: str | None, profile: str) -> tuple[Pick, ...]:
    """Best first: what to use for `language` on `profile` hardware."""
    return group_for(language).for_profile(profile)

"""What can be selected: engines, models, languages and where they download from.

Pure data plus a few lookups. Nothing here imports a model library, so the UI,
the CLI and the tests can read the catalog cheaply.
"""

from __future__ import annotations

SPEECH_REPOS = {
    "nemotron": "nvidia/Nemotron-3-Diarization",
}

DEFAULT_WHISPER_MODEL = "large-v3-turbo"

WHISPER_MODELS: dict[str, str] = {
    "tiny": "multilingual · fastest, lowest quality",
    "base": "multilingual · very fast",
    "small": "multilingual · fast, good for testing",
    "medium": "multilingual · balanced",
    "large-v3": "multilingual · best quality (slow on CPU)",
    "large-v3-turbo": "multilingual · near-large quality, much faster",
    "turbo": "multilingual · alias of large-v3-turbo",
    "distil-large-v3": "English only · fast distilled large",
    "distil-large-v3.5": "English only · newest distilled large",
    "distil-medium.en": "English only · fast distilled medium",
    "distil-small.en": "English only · fastest distilled",
}

MLX_MODEL_REPOS: dict[str, str] = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "distil-large-v3": "mlx-community/distil-whisper-large-v3",
    "distil-large-v3.5": "mlx-community/distil-whisper-large-v3.5",
    "distil-medium.en": "mlx-community/distil-whisper-medium.en",
    "distil-small.en": "mlx-community/distil-whisper-small.en",
}


WHISPER_LANGUAGES: dict[str, str] = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
    "yue": "cantonese",
}


COHERE_LANGUAGES = {
    code: WHISPER_LANGUAGES[code]
    for code in ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
}
COHERE_MODELS = {
    "cohere-transcribe-2.0": "14 languages · 2B parameters",
    "cohere-transcribe-2.0-nano": "14 languages · 450M parameters",
}
COHERE_FILES = [
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def mlx_repo_for(model: str) -> str:
    """HF repo for an MLX Whisper model, with a fallback for unknown keys."""
    return MLX_MODEL_REPOS.get(model, f"mlx-community/whisper-{model}-mlx")


def whisper_repo_for(model: str, backend: str) -> str | None:
    """HuggingFace repo a (resolved) backend maps a model to, or None if unknown."""
    if backend == "mlx":
        return mlx_repo_for(model)
    # Metadata lookup must not import PyAV into the UI/pyannote process.
    if model in ("large-v3-turbo", "turbo"):
        return "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    if model == "distil-large-v3.5":
        return "distil-whisper/distil-large-v3.5-ct2"
    if model.startswith("distil-"):
        return "Systran/faster-distil-whisper-" + model.removeprefix("distil-")
    if model in WHISPER_MODELS or model in (
        "tiny.en",
        "base.en",
        "small.en",
        "medium.en",
        "large-v1",
        "large-v2",
        "large",
    ):
        return "Systran/faster-whisper-" + ("large-v3" if model == "large" else model)
    return None

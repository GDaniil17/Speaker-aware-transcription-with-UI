"""Settings sidebar: engine, model, language, speakers, audio range, advanced."""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass, field

import streamlit as st

from speaker_transcribe.catalog import (
    DEFAULT_WHISPER_MODEL,
    DIARIZATION_MODEL,
    ENGINES,
    GIGAAM_MODELS,
    GIGAAM_VERSIONS,
    SPEECH_REPOS,
    WHISPER_LANGUAGES,
    WHISPER_MODELS,
    gigaam_languages,
    gigaam_version,
    is_english_only_model,
)
from speaker_transcribe.chunking import (
    DEFAULT_CHUNK_LADDER,
    DEFAULT_STALL_TIMEOUT,
    format_ladder,
    parse_ladder,
)
from speaker_transcribe.config import Settings, get_hf_token
from speaker_transcribe.engine_install import (
    engine_install_hint,
    install_command,
    install_engine,
    replaced_engine,
)
from speaker_transcribe.file_queue import max_file_workers
from speaker_transcribe.guide import estimated_bytes
from speaker_transcribe.hub import diarization_model_cached
from speaker_transcribe.model_downloads import (
    ModelDownloadTask,
    active_model_download_task,
    download_size,
    get_model_download_task,
    model_is_cached,
    start_model_download,
)
from speaker_transcribe.runtime import (
    PARAKEET_BACKEND_LABELS,
    describe_runtime,
    detect_backend,
    detect_device,
    engine_available,
    faster_whisper_available,
    mlx_available,
    parakeet_backend,
)
from speaker_transcribe.ui import dictionaries, guide
from speaker_transcribe.ui.formatting import format_duration, format_size
from speaker_transcribe.ui.i18n import locale_key, progress_text, tr
from speaker_transcribe.ui.storage import open_storage

TEMPERATURE_PRESETS: dict[str, float | tuple[float, ...]] = {
    "Fallback schedule": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "0.0 deterministic": 0.0,
    "0.2": 0.2,
    "0.4": 0.4,
    "0.6": 0.6,
    "0.8": 0.8,
    "1.0 creative": 1.0,
}
TEMPERATURE_OPTIONS = [*TEMPERATURE_PRESETS, "Custom value"]


@dataclass
class Choices:
    """Everything the sidebar decided, plus whether a run can start."""

    engine: str
    engine_ok: bool
    model_ready: bool
    diarize: bool
    diar_cached: bool
    hf_token: str
    ladder_error: str = ""
    file_workers: int = 0
    # Settings fields other than input_path and hf_token.
    options: dict[str, object] = field(default_factory=dict)

    def setup_hint(self) -> str:
        """Next step when Settings is collapsed."""
        if not self.engine_ok:
            return tr("Install the selected engine in Settings.")
        if not self.model_ready:
            if (
                self.options.get("diarization_model") == SPEECH_REPOS["nemotron"]
                and not self.diar_cached
            ):
                return tr("Set up Nemotron 3 in Settings → Identify speakers.")
            return tr("Download the selected model in Settings to start processing.")
        if self.ladder_error:
            return tr("Settings") + " · " + self.ladder_error
        if self.needs_token:
            return tr("In Settings, enter a Hugging Face token for pyannote or select Nemotron 3.")
        return ""

    def summary(self) -> str:
        model = self.options["whisper_model"]
        speakers = tr("Transcription only")
        if self.diarize:
            speakers = (
                "Nemotron 3"
                if self.options.get("diarization_model") == SPEECH_REPOS["nemotron"]
                else "pyannote"
            )
        return f"{model} · {speakers}"

    @property
    def can_run(self) -> bool:
        return (
            self.engine_ok and self.model_ready and not self.ladder_error and not self.needs_token
        )

    @property
    def needs_token(self) -> bool:
        """Diarization is on but its model is neither cached nor downloadable."""
        return (
            self.diarize
            and self.options.get("diarization_model", DIARIZATION_MODEL) == DIARIZATION_MODEL
            and not self.diar_cached
            and not self.hf_token
        )

    def settings_for(self, input_path: str) -> Settings:
        return Settings(input_path=input_path, hf_token=self.hf_token or None, **self.options)


def _apply_preset(filters):
    state = st.session_state
    preset = state.preset
    if preset == "Custom":
        return
    state.diarize = preset != "Lecture"
    if state.diarize:
        state.min_speakers = 2
        state.max_speakers = 2 if preset == "Interview" else 8
    if len(filters) > 1:
        state.silence_filter = "silero" if "silero" in filters else "gigaam"


def _manual():
    st.session_state.preset = "Custom"


@st.cache_data(show_spinner=False)
def _cuda_devices():
    try:
        import torch

        if torch.cuda.is_available():
            return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except (ImportError, RuntimeError):
        pass
    return []


def _hardware_options(engine, model):
    with st.expander(tr("Hardware")):
        cores = os.cpu_count() or 1
        manual = st.toggle(tr("Set CPU threads"), key="manual_cpu")
        threads = st.number_input(
            tr("CPU threads per file"),
            1,
            cores,
            min(cores, 8),
            disabled=not manual,
            key="hardware_threads",
        )
        st.caption(tr("Logical CPUs available") + " · " + str(cores))
        devices = {"auto": tr("Auto"), "cpu": "CPU"}
        if mlx_available() or importlib.util.find_spec("torch"):
            from speaker_transcribe.runtime import mps_available

            if mps_available():
                devices["mps"] = "Apple GPU · MPS / MLX"
        for index, name in enumerate(_cuda_devices()):
            devices[f"cuda:{index}"] = f"CUDA {index} · {name}"
        selected = st.selectbox(
            tr("Recognition device"),
            list(devices),
            format_func=devices.get,
            key="recognition_device",
        )
        options = {
            "cpu_threads": int(threads) if manual else 0,
            "gigaam_workers": int(threads) if manual else 0,
        }
        if selected != "auto":
            if engine == "whisper":
                options.update(backend="mlx" if selected == "mps" else "faster-whisper")
            if (
                engine == "gigaam"
                and not model.startswith(("gigaam-v4-", "gigaam-multilingual-"))
                and selected != "cpu"
            ):
                st.caption(tr("This model uses CPU."))
                selected = "cpu"
            options.update(
                device=selected
                if engine in ("cohere", "qwen3-asr", "canary", "voxtral")
                or selected.startswith("cuda")
                else "cpu",
                compute_type="float16" if selected.startswith("cuda") else "int8",
                gigaam_device="mps" if selected == "mps" else "cpu",
                diarization_device=selected,
            )
        return options


def render_sidebar(basic_mode: bool) -> Choices:
    """Draw the settings sidebar and return what was chosen."""
    with st.sidebar:
        _header()
        filters = {"off": tr("Off")}
        if not basic_mode and importlib.util.find_spec("gigaam"):
            filters["gigaam"] = "GigaAM VAD"
        if faster_whisper_available():
            filters["silero"] = "Silero VAD"
        presets = ["Custom"]
        if not basic_mode:
            presets.extend(["Interview", "Meeting"])
        if len(filters) > 1 or not basic_mode:
            presets.append("Lecture")
        if len(presets) > 1:
            st.selectbox(
                tr("Preset"),
                presets,
                key="preset",
                format_func=tr,
                on_change=_apply_preset,
                args=(filters,),
                help=tr("Sets speakers and silence filtering for the next run."),
            )

        st.markdown("**" + tr("Transcription") + "**")
        engine, engine_ok = _engine_picker(basic_mode)
        options, resolved_backend = _model_and_language(engine, basic_mode)
        guide.hint(engine, options["language"])
        options.update(_hardware_options(engine, str(options["whisper_model"])))
        if "backend" in options and options["backend"] != "auto":
            resolved_backend = str(options["backend"])
        model_ready = _model_download(
            engine, str(options["whisper_model"]), resolved_backend, engine_ok
        )
        if st.button(
            tr("Which model should I choose?"),
            key="guide_open_sidebar",
            icon=":material/help:",
            use_container_width=True,
        ):
            guide.open_guide(options["language"])
        if st.button(tr("Manage storage"), icon=":material/hard_drive:", use_container_width=True):
            open_storage()
        st.divider()

        st.markdown("**" + tr("Audio and speakers") + "**")
        if len(filters) > 1:
            options["silence_filter"] = st.selectbox(
                tr("Skip silence before transcription"),
                list(filters),
                format_func=filters.get,
                key="silence_filter",
                on_change=_manual,
                help=tr("Keep original timestamps. GigaAM VAD downloads once."),
            )
        diarize, diar_cached, hf_token, speakers = _speakers(basic_mode)
        if speakers.get("diarization_model") == SPEECH_REPOS["nemotron"]:
            model_ready = model_ready and diar_cached
        options.update(speakers, diarize=diarize)
        st.divider()
        with st.container():
            options["dictionary"] = dictionaries.render(engine)
        if engine == "qwen3-asr":
            with st.expander(tr("Context prompt")):
                options["initial_prompt"] = (
                    st.text_area(
                        tr("Context prompt"),
                        key="qwen_context",
                        help=tr(
                            "Plain text or comma-separated names, without instructions or JSON."
                        ),
                    ).strip()
                    or None
                )
        options.update(_audio_range())
        recovery, ladder_error = _advanced(engine, resolved_backend)
        if speakers.get("min_speakers", 1) > speakers.get("max_speakers", 5):
            ladder_error = tr("Minimum cannot exceed maximum.")
        options.update(recovery)
        with st.expander(tr("Interface and export")):
            st.toggle(
                tr("Customize ZIP"),
                key="custom_zip",
                value=True,
                help=tr("Choose recordings and formats before downloading."),
            )
    return Choices(
        engine=engine,
        engine_ok=engine_ok,
        model_ready=model_ready,
        diarize=diarize,
        diar_cached=diar_cached,
        hf_token=hf_token,
        ladder_error=ladder_error,
        file_workers=st.session_state.file_workers,
        options=options,
    )


def _header() -> None:
    heading, locale = st.columns([3, 2], vertical_alignment="center")
    heading.html(
        '<div role="heading" aria-level="2" '
        'style="height: 40px; display: flex; align-items: center; '
        'font-size: 20px; font-weight: 600; line-height: 24px">'
        f"{tr('Settings')}</div>",
    )
    locale.selectbox(
        "Interface language",
        ["EN", "RU"],
        key="ui_language",
        label_visibility="collapsed",
        help="Interface language / Язык интерфейса",
    )


def _engine_picker(basic_mode: bool) -> tuple[str, bool]:
    order = ["whisper", "gigaam", *(key for key in ENGINES if key not in {"whisper", "gigaam"})]
    engine = st.selectbox(
        tr("Engine"),
        order[:1] if basic_mode else order,
        format_func=lambda key: ENGINES[key].label,
        help=tr("Choose the transcription engine. Whisper is the default."),
        key="engine_select",
    )
    engine_ok = engine_available(engine)
    if st.session_state.pop("_engine_installed", None) == engine:
        st.success(tr("Engine installed. Download its model next."))
    if not engine_ok:
        _install_engine_prompt(engine)
    return engine, engine_ok


def _install_engine_prompt(engine: str) -> None:
    st.warning(tr("This engine needs an optional package."))
    if replaced := replaced_engine(engine):
        st.caption(
            tr("Installing it removes {engine}: they need different Transformers versions.").format(
                engine=ENGINES[replaced].label
            )
        )
    if install_command(engine) is None:
        st.caption(tr("Run this app from the project environment to install here."))
        st.code(engine_install_hint(engine), language="bash")
        return
    if not st.button(
        f"↓ {tr('Install engine')} · {ENGINES[engine].label if engine in ENGINES else 'Nemotron'}",
        key=f"install_engine_{engine}",
        use_container_width=True,
        help=f"{tr('Install from a terminal instead:')} {engine_install_hint(engine)}",
    ):
        return
    with st.status(tr("Installing engine…"), expanded=True) as status:
        output = st.empty()
        recent: list[str] = []

        def show_install_line(line: str) -> None:
            recent.append(line)
            output.code("\n".join(recent[-8:]), language="text")

        try:
            install_engine(engine, show_install_line)
            importlib.invalidate_caches()
            if not engine_available(engine):
                raise RuntimeError(tr("Restart the app to use the installed engine."))
        except Exception as exc:
            status.update(label=tr("Engine installation failed"), state="error")
            st.error(f"{tr('Engine installation failed')}: {exc}")
        else:
            status.update(label=tr("Engine installed. Download its model next."), state="complete")
            st.session_state["_engine_installed"] = engine
            st.rerun()


def _language_picker(
    engine_key: str, languages: dict[str, str] | None, title_case: bool
) -> str | None:
    """Recording-language selector; None means auto-detect."""
    if languages is None:  # the engine detects the language itself
        st.selectbox(
            tr("Recording language"),
            ["auto"],
            format_func=lambda _: tr("Auto-detect"),
            disabled=True,
            key=locale_key(f"language_{engine_key}", ["auto"]),
        )
        return None
    if len(languages) == 1:
        (code,) = languages
        st.selectbox(
            tr("Recording language"),
            [code],
            format_func=lambda c: f"{languages[c]} ({c})",
            disabled=True,
            key=locale_key(f"language_{engine_key}", [code]),
        )
        return code

    def name(code: str) -> str:
        return languages[code].title() if title_case else languages[code]

    codes = ["auto"] + sorted(languages, key=lambda c: languages[c])
    choice = st.selectbox(
        tr("Recording language"),
        codes,
        format_func=lambda c: tr("Auto-detect") if c == "auto" else f"{name(c)} ({c})",
        key=locale_key(f"language_{engine_key}", codes),
    )
    return None if choice == "auto" else choice


def _model_and_language(engine: str, basic_mode: bool) -> tuple[dict[str, object], str]:
    """Backend, model and recording language. Returns (options, resolved backend)."""
    device, compute_type = detect_device()
    backend = "auto"
    if engine == "whisper":
        backend_options = ["Auto"]
        if mlx_available():
            backend_options.append("mlx")
        if faster_whisper_available():
            backend_options.append("faster-whisper")
        # The quick-start launcher tells the UI which backend it installed.
        default_backend = os.environ.get("SPEAKER_TRANSCRIBE_BACKEND", "Auto")
        compute = st.expander(tr("Computing"))
        backend_label = compute.selectbox(
            tr("Backend"),
            backend_options,
            index=backend_options.index(default_backend)
            if basic_mode and default_backend in backend_options
            else 0,
            format_func=tr,
            help=tr("MLX uses the Apple Silicon GPU. faster-whisper uses CUDA or CPU."),
            key=locale_key("backend_select", backend_options),
        )
        backend = "auto" if backend_label == "Auto" else backend_label
        resolved_backend = detect_backend() if backend == "auto" else backend
        runtime_label = describe_runtime(resolved_backend, device, compute_type)
    else:
        resolved_backend = "auto"
        runtime_label = ENGINES[engine].label
        if engine == "parakeet" and (parakeet := parakeet_backend()):
            runtime_label += f" · {PARAKEET_BACKEND_LABELS[parakeet]}"
    if engine == "whisper":
        compute.caption(runtime_label)
    elif engine == "parakeet":
        st.caption(runtime_label)

    if engine == "whisper":
        models = list(WHISPER_MODELS)
        model = st.selectbox(
            tr("Model"), models, index=models.index(DEFAULT_WHISPER_MODEL), key="model_whisper"
        )
        if is_english_only_model(model):
            language = _language_picker("whisper_en", {"en": "English"}, title_case=False)
        else:
            language = _language_picker("whisper", WHISPER_LANGUAGES, title_case=True)
    else:
        eng = ENGINES[engine]
        if engine == "gigaam":
            model = _gigaam_model_picker()
        else:
            model = st.selectbox(tr("Model"), list(eng.models), key=f"model_{engine}")
        languages = gigaam_languages(model) if engine == "gigaam" else eng.languages
        if engine == "canary":
            language = st.selectbox(
                tr("Recording language"),
                list(languages),
                index=list(languages).index("en"),
                format_func=lambda c: languages[c].title(),
                key="canary_language",
            )
        else:
            language = _language_picker(engine, languages, title_case=False)
        if engine == "voxtral":
            st.caption(tr("Realtime model in file mode. Timestamps follow audio windows."))

    options = {"engine": engine, "whisper_model": model, "language": language, "backend": backend}
    if engine == "canary":
        targets = list(languages) if language == "en" else ["en"]
        options["translation_target"] = st.selectbox(
            tr("Translate speech to"),
            [None, *[c for c in targets if c != language]],
            format_func=lambda c: languages[c].title() if c else tr("Off"),
            key="target_" + language,
        )
    return options, resolved_backend


def _gigaam_model_picker() -> str:
    """GigaAM version first, then that version's model variants."""
    versions = list(GIGAAM_VERSIONS)
    version = st.radio(
        tr("GigaAM version"),
        versions,
        format_func=lambda v: GIGAAM_VERSIONS[v],
        horizontal=True,
        help=tr(
            "v4 supports Russian and English, Multilingual-v2 supports 21 languages; "
            "both add punctuation and capitals (PyTorch)."
        ),
        key="gigaam_version",
    )
    models = [m for m in GIGAAM_MODELS if gigaam_version(m) == version]
    recommended = next(iter(GIGAAM_MODELS))
    model = st.selectbox(
        tr("Model"),
        models,
        format_func=lambda m: f"{m} · {tr('recommended')}" if m == recommended else m,
        key=f"model_gigaam_{version}",
    )

    return model


@st.fragment(run_every=0.5)
def _download_progress(task: ModelDownloadTask) -> None:
    """Follow a server-owned download, including after the page is refreshed."""
    stage, fraction, eta, _error, done, elapsed = task.snapshot()
    if done:
        st.rerun()
    repo, _, step = stage.partition(" · ")
    localized_stage = f"{repo} · {progress_text(step)}" if step else tr(stage)
    label = f"{localized_stage} · {fraction:.0%} · {format_duration(elapsed)}"
    if eta is not None and eta > 0:
        label += f" / ~{format_duration(eta)}"
    st.progress(fraction, text=label)


def _model_download(engine: str, model: str, resolved_backend: str, engine_ok: bool) -> bool:
    """Model status and the download button. Returns True when the model is ready."""
    download_task = get_model_download_task(engine, model, resolved_backend)
    active_download = active_model_download_task()
    downloading_this = active_download is not None and active_download is download_task
    download_error = download_task.snapshot()[3] if download_task is not None else None
    model_ready = not downloading_this and model_is_cached(engine, model, resolved_backend)
    estimate = estimated_bytes(
        engine, model, parakeet_backend() if engine == "parakeet" else resolved_backend
    )
    hint = f" · ≈ {format_size(estimate)}" if estimate else ""
    if model_ready:
        st.caption(f"✓ {tr('Downloaded and ready')}{hint}")
        return True
    if hint and (active_download or not engine_ok):
        st.caption(tr("Disk") + hint)
    if not engine_ok:
        return False

    size_label = hint  # what still has to be downloaded, when the Hub can tell us
    display_name = "Nemotron 3" if engine == "nemotron" else model
    if downloading_this:
        st.info(f"↓ {tr('Downloading model…')} · **{display_name}**")
    elif active_download is not None:
        st.info(f"{tr('Another model is downloading.')} · **{active_download.model}**")
    else:
        size = download_size(engine, model, resolved_backend)
        if size:
            size_label = f" · {format_size(size)}"
        elif (
            engine == "whisper"
            and model in ("distil-large-v3.5", "distil-small.en")
            and resolved_backend == "mlx"
        ):
            st.caption(
                tr(
                    "MLX repository unavailable? Choose faster-whisper under Computing if "
                    "installed."
                )
            )
        st.info(f"↓ {tr('Download required')} · **{display_name}**{size_label}")
        if download_error:
            st.error(f"{tr('Model download failed')}: {download_error}")
    if active_download is not None:
        button_label = tr("Downloading model…")
    elif download_error:
        button_label = tr("Retry download")
    else:
        button_label = tr("Download model")
    if st.button(
        button_label,
        icon=":material/download:",
        key="download_nemotron" if engine == "nemotron" else "download_selected_model",
        use_container_width=True,
        disabled=active_download is not None,
    ):
        try:
            start_model_download(engine, model, resolved_backend)
            st.rerun()
        except Exception as exc:
            st.error(f"{tr('Model download failed')}: {exc}")
    if active_download is not None and (engine != "nemotron" or downloading_this):
        _download_progress(active_download)
    return False


def _speakers(basic_mode: bool) -> tuple[bool, bool, str, dict[str, object]]:
    """Speaker identification. Returns (diarize, model cached, token, options)."""
    diar_cached = not basic_mode and diarization_model_cached(DIARIZATION_MODEL)
    env_token = (get_hf_token() or "").strip()
    hf_token = env_token
    diarize = st.toggle(
        tr("Identify speakers"),
        value=None
        if "diarize" in st.session_state
        else (not basic_mode and (diar_cached or bool(hf_token.strip()))),
        disabled=basic_mode,
        help=tr("Automatically assign transcript lines to speakers."),
        key="diarize",
        on_change=_manual,
    )
    # Streamlit discards widget values when a conditional control disappears.
    if not diarize or st.session_state.get("speaker_method") == "nemotron":
        for key in ("min_speakers", "max_speakers"):
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
    if basic_mode or not diarize:
        if "speaker_method" in st.session_state:
            st.session_state.speaker_method = st.session_state.speaker_method
        if basic_mode:
            st.caption(tr("Speaker identification needs the full setup (start with --full)."))
        else:
            st.caption(tr("Transcription only; you can edit speaker labels later."))
        return False, diar_cached, env_token, {"min_speakers": 1, "max_speakers": 5}

    method = st.selectbox(
        tr("Speaker identification model"),
        ["pyannote", "nemotron"],
        format_func=lambda k: (
            "pyannote · Community-1" if k == "pyannote" else "NVIDIA · Nemotron 3"
        ),
        key="speaker_method",
        help=tr("Use pyannote to set a speaker range. Nemotron counts speakers automatically."),
    )
    if method == "nemotron":
        st.caption(tr("Automatic speaker detection · Up to 8 speakers"))
        installed = engine_available("nemotron")
        if not installed:
            _install_engine_prompt("nemotron")
        cached = _model_download("nemotron", SPEECH_REPOS["nemotron"], "auto", installed)
        return True, installed and cached, "", {"diarization_model": SPEECH_REPOS["nemotron"]}

    size = format_size(estimated_bytes("pyannote", DIARIZATION_MODEL))
    if diar_cached:
        st.caption(f"✓ {tr('Ready offline')} · ≈ {size}")
    else:
        st.caption(tr("First download") + f" · ≈ {size}")
        hf_token = _pyannote_access(env_token)

    low = st.session_state.get("min_speakers", 2)
    high = st.session_state.get("max_speakers", 5)
    count = str(low) if low == high else f"{low}–{high}"
    with st.expander(f"{tr('Speaker count')} · {count}", expanded=low > high):
        st.caption(tr("Know the exact count? Set both values to the same number."))
        left, right = st.columns(2)
        minimum = left.number_input(
            tr("Minimum"),
            1,
            20,
            None if "min_speakers" in st.session_state else 2,
            key="min_speakers",
            on_change=_manual,
        )
        maximum = right.number_input(
            tr("Maximum"),
            1,
            20,
            None if "max_speakers" in st.session_state else 5,
            key="max_speakers",
            on_change=_manual,
        )
    if minimum > maximum:
        st.error(tr("Minimum cannot exceed maximum."))
    return True, diar_cached, hf_token, {"min_speakers": int(minimum), "max_speakers": int(maximum)}


def _pyannote_access(env_token: str) -> str:
    """Ask for credentials only for the initial gated download."""
    requested = st.session_state.pop("show_pyannote_access", False)
    with st.expander(tr("Hugging Face access for pyannote"), expanded=requested or not env_token):
        if not env_token or requested:
            st.caption(tr("A Hugging Face token is needed once to download the speaker model."))
        else:
            st.caption(tr("Token found in settings."))
        st.markdown(
            f"1. [{tr('Open the pyannote model page')}](https://huggingface.co/{DIARIZATION_MODEL})"
            f" — {tr('Sign in and accept the model terms.')}\n"
            f"2. [{tr('Create a token')}](https://huggingface.co/settings/tokens)"
            f" — {tr('Use a Read token from the same account.')}"
        )
        typed = st.text_input(
            tr("Hugging Face token"),
            type="password",
            placeholder="HF_TOKEN (.env)" if env_token else "hf_…",
            key="hf_token_input",
            help=tr("The token entered here is kept for this session.")
            + " "
            + tr("Fine-grained tokens need read access to public gated repositories."),
        )
    token = typed.strip() or env_token
    if not token:
        st.caption(tr("Without a token, select Nemotron 3 or turn off speaker identification."))
    return token


def _audio_range() -> dict[str, object]:
    modes = ["Whole file", "First N seconds", "Time range"]
    with st.expander(tr("Audio range")):
        mode = st.radio(
            tr("Audio range"),
            modes,
            format_func=tr,
            label_visibility="collapsed",
            key=locale_key("fragment_mode", modes),
        )
        start, duration = 0.0, None
        if mode == "First N seconds":
            duration = float(st.number_input(tr("Seconds"), 5, 36000, 60, step=5, key="first_n"))
        elif mode == "Time range":
            start = float(st.number_input(tr("Start (s)"), 0, 36000, 0, step=5, key="range_start"))
            end = float(st.number_input(tr("End (s)"), 1, 36000, 120, step=5, key="range_end"))
            duration = max(0.0, end - start)
    return {"start": start, "duration": duration}


def _normalize_file_workers(value, limit):
    if isinstance(value, str):
        text = value.strip().casefold()
        if text in ("sequential", "последовательно"):
            value = 1
        elif text in ("auto", "автоматически"):
            value = 0
        else:
            try:
                value = int(text)
            except ValueError:
                value = 0
    if type(value) is not int:
        value = 0
    return min(limit, max(0, value))


def _advanced(engine: str, resolved_backend: str) -> tuple[dict[str, object], str]:
    """Stall recovery and decoder parameters. Returns (options, chunk-ladder error)."""
    with st.expander(tr("Advanced settings")):
        limit = max_file_workers()
        labels = {0: tr("Auto"), 1: tr("Sequential")}
        labels.update({i: str(i) for i in range(2, limit + 1)})
        previous = st.session_state.get("file_workers", 0)
        normalized = _normalize_file_workers(previous, limit)
        if type(previous) is not int or previous != normalized:
            st.session_state.file_workers = normalized
        st.selectbox(
            tr("Parallel processing"),
            list(labels),
            format_func=labels.get,
            key="file_workers",
            help=tr("Auto considers the model, device and speaker identification."),
        )
        options, ladder_error = _stall_recovery()
        if engine == "whisper":
            options.update(_whisper_parameters(resolved_backend))
    return options, ladder_error


def _stall_recovery() -> tuple[dict[str, object], str]:
    ladder: tuple[float, ...] = DEFAULT_CHUNK_LADDER
    ladder_error = ""
    with st.expander(tr("Recovery for long files")):
        st.caption(tr("If progress stops, retry the recording in smaller pieces."))
        chunk_fallback = st.checkbox(
            tr("Split into chunks when a run stalls"), value=True, key="chunk_fallback"
        )
        stall_timeout = st.number_input(
            tr("Stall timeout (seconds)"),
            min_value=0,
            max_value=7200,
            value=int(DEFAULT_STALL_TIMEOUT),
            step=30,
            key="stall_timeout",
        )
        ladder_text = st.text_input(
            tr("Chunk ladder (minutes)"),
            value=format_ladder(DEFAULT_CHUNK_LADDER),
            disabled=not chunk_fallback,
            key="chunk_ladder",
        )
        try:
            ladder = parse_ladder(ladder_text)
        except ValueError as exc:
            ladder_error = str(exc)
            st.error(f"{tr('Chunk ladder (minutes)')}: {ladder_error}")
        whole_first = st.checkbox(tr("Try the whole file first"), value=True, key="whole_first")
        fail_on_stall = st.checkbox(
            tr("Fail if some audio stalls at every chunk size"), value=False, key="fail_on_stall"
        )
    options = {
        "stall_timeout": float(stall_timeout),
        "chunk_fallback": chunk_fallback,
        "chunk_ladder": ladder,
        "try_whole_file_first": whole_first,
        "skip_failed_chunks": not fail_on_stall,
    }
    return options, ladder_error


def _whisper_parameters(resolved_backend: str) -> dict[str, object]:
    beam_options = ["Auto", 1, 2, 3, 4, 5]
    beam_choice = st.selectbox(
        tr("Beam size"),
        beam_options,
        format_func=lambda value: tr(value) if isinstance(value, str) else str(value),
        key=locale_key("beam_size", beam_options),
    )
    options: dict[str, object] = {
        "beam_size": None if beam_choice == "Auto" else int(beam_choice),
    }
    if resolved_backend != "mlx" and st.session_state.get("silence_filter", "off") == "off":
        options["vad_filter"] = st.checkbox(
            tr("VAD filter (skip silence)"), value=True, key="vad_filter"
        )
    with st.expander(tr("Advanced Whisper parameters")):
        options["word_timestamps"] = st.checkbox(
            tr("Word timestamps (slower)"), key="word_timestamps"
        )
        temperature_label = st.selectbox(
            tr("Temperature"),
            TEMPERATURE_OPTIONS,
            format_func=tr,
            key=locale_key("temperature", TEMPERATURE_OPTIONS),
        )
        if temperature_label == "Custom value":
            options["temperature"] = float(
                st.number_input(
                    tr("Custom value"),
                    min_value=0.0,
                    max_value=1.0,
                    value=0.0,
                    step=0.01,
                    format="%.2f",
                    key="custom_temperature",
                )
            )
        else:
            options["temperature"] = TEMPERATURE_PRESETS[temperature_label]
        options["condition_on_previous_text"] = st.checkbox(
            tr("Condition on previous text"), value=True, key="condition_previous"
        )
        prompt = st.text_area(
            tr("Initial prompt"),
            height=80,
            key="initial_prompt",
            help=tr("Plain text or comma-separated names, without instructions or JSON."),
        ).strip()
        options["initial_prompt"] = prompt or None
        options["chunk_length"] = int(
            st.slider(tr("Chunk length (s)"), 15, 30, 30, 15, key="whisper_chunk_length_v2")
        )
        options["compression_ratio_threshold"] = float(
            st.number_input(
                tr("Compression ratio threshold"), 0.0, 10.0, 2.4, 0.1, key="compression_ratio"
            )
        )
        options["log_prob_threshold"] = float(
            st.number_input(
                tr("Log probability threshold"), -10.0, 0.0, -1.0, 0.1, key="log_probability"
            )
        )
        options["no_speech_threshold"] = float(
            st.slider(tr("No-speech threshold"), 0.0, 1.0, 0.6, 0.05, key="no_speech")
        )
        if st.checkbox(tr("Hallucination silence guard"), value=False, key="hallucination_guard"):
            options["hallucination_silence_threshold"] = float(
                st.slider(
                    tr("Silence guard threshold (s)"),
                    0.5,
                    10.0,
                    2.0,
                    0.5,
                    key="silence_guard_threshold",
                )
            )
        if resolved_backend != "mlx":
            options["batch_size"] = int(st.slider(tr("Batch size"), 1, 32, 8, 1, key="batch_size"))
    return options

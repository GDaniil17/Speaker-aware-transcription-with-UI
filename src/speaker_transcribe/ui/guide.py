"""The model guide: which engine to use for a language, and how fast it runs.

Two entry points. `hint` sits under the sidebar's language selector and offers
the better engine for the chosen language in one click; `open_guide` is the full
guide, for choosing before a run or comparing hardware.
"""

from __future__ import annotations

import streamlit as st

from speaker_transcribe.catalog import (
    COHERE_LANGUAGES,
    ENGINES,
    GIGAAM_MULTILINGUAL_V2_LANGUAGES,
    PARAKEET_LANGUAGES,
    QWEN3_ASR_LANGUAGES,
    SENSEVOICE_LANGUAGES,
    VOXTRAL_LANGUAGES,
    WHISPER_LANGUAGES,
    gigaam_languages,
    gigaam_version,
)
from speaker_transcribe.guide import (
    GROUPS,
    M4_PEAK_GIB,
    OTHER,
    PROFILES,
    Pick,
    estimated_bytes,
    group_for,
    minutes_per_hour,
    picks_for,
    speed,
)
from speaker_transcribe.runtime import hardware_profile
from speaker_transcribe.ui.formatting import format_size
from speaker_transcribe.ui.i18n import is_russian, tr

PROFILE_LABELS = {"cpu": "CPU only", "mlx": "Mac with Apple chip", "cuda": "NVIDIA GPU"}

ENGINE_LANGUAGES: dict[str, dict[str, str]] = {
    "whisper": WHISPER_LANGUAGES,
    "gigaam": GIGAAM_MULTILINGUAL_V2_LANGUAGES,
    "cohere": COHERE_LANGUAGES,
    "canary": PARAKEET_LANGUAGES,
    "voxtral": VOXTRAL_LANGUAGES,
    "parakeet": PARAKEET_LANGUAGES,
    "qwen3-asr": QWEN3_ASR_LANGUAGES,
    "sensevoice": SENSEVOICE_LANGUAGES,
}


def pick_label(pick: Pick) -> str:
    """'GigaAM (Sber) · gigaam-v4-rnnt'."""
    return f"{ENGINES[pick.engine].label} · {pick.model}"


def speed_text(pick: Pick, profile: str) -> str:
    """'about 0.5 min per hour of audio (130× real time)', or why there is none."""
    times = speed(pick, profile)
    if times is None:
        return tr("speed not measured on this hardware")
    minutes = minutes_per_hour(times)
    shown = f"{minutes:.0f}" if minutes >= 2 else f"{minutes:.1f}"
    return tr("about {minutes} min per hour of audio ({times}× real time)").format(
        minutes=shown, times=f"{times:g}"
    )


def _peak(model: str) -> str:
    peak = M4_PEAK_GIB.get(model.split("/")[-1])
    if not peak:
        return "—"
    return (
        f"{peak:.2f} GiB".replace(".", ",").replace("GiB", "ГиБ")
        if is_russian()
        else f"{peak:.2f} GiB"
    )


def _size_text(pick: Pick, profile: str) -> str:
    size = estimated_bytes(pick.engine, pick.model, profile)
    text = tr("Disk") + f" ≈ {format_size(size)}" if size else ""
    if profile == "mlx" and pick.model in M4_PEAK_GIB:
        text += " · " + tr("Peak RAM on M4 Pro") + " " + _peak(pick.model)
    return text


def _resources(profile: str) -> None:
    st.caption(
        tr(
            "Approximate disk sizes vary by backend. RAM is the measured peak of one M4 "
            "Pro worker on short clips or full meetings for diarization. A dash means "
            "unmeasured."
        )
    )
    rows = []
    for key, engine in ENGINES.items():
        for model in engine.models:
            if model == "turbo":
                continue
            rows.append((key, engine.label, model))
    rows.append(("pyannote", "pyannote", "speaker-diarization-community-1"))
    rows.append(("nemotron", "NVIDIA", "Nemotron-3-Diarization"))
    data = []
    for key, label, model in rows:
        size = estimated_bytes(key, model, profile)
        data.append(
            {
                tr("Engine"): label,
                tr("Model"): model,
                tr("Disk"): "≈ " + format_size(size) if size else "—",
                tr("Peak RAM on M4 Pro"): _peak(model),
            }
        )
    st.dataframe(data, hide_index=True, use_container_width=True)


def apply_pick(pick: Pick, language: str | None) -> None:
    """Select the pick's engine, model and language in the sidebar."""
    state = st.session_state
    state["engine_select"] = pick.engine
    if pick.engine == "whisper":
        state["model_whisper"] = pick.model
        languages, key = WHISPER_LANGUAGES, "whisper"
    elif pick.engine == "gigaam":
        version = gigaam_version(pick.model)
        state["gigaam_version"] = version
        state[f"model_gigaam_{version}"] = pick.model
        languages, key = gigaam_languages(pick.model), "gigaam"
    else:
        state[f"model_{pick.engine}"] = pick.model
        languages, key = ENGINES[pick.engine].languages, pick.engine
    if language and languages and language in languages:
        for locale in ("EN", "RU"):
            state[f"language_{key}_{locale}"] = language


def hint(engine: str, language: str | None) -> None:
    """Under the language selector: offer the best engine for that language."""
    if not language:
        return
    profile = hardware_profile()
    group = group_for(language)
    best = picks_for(language, profile)[0]
    if group is OTHER or best.engine == engine:
        return
    st.caption(
        tr("For {language}, {engine} is the better choice on this computer: {why}").format(
            language=tr(group.name), engine=ENGINES[best.engine].label, why=tr(best.why)
        )
    )
    st.button(
        tr("Switch to {engine}").format(engine=ENGINES[best.engine].label),
        key="guide_hint_switch",
        icon=":material/swap_horiz:",
        on_click=apply_pick,
        args=(best, language),
        use_container_width=True,
    )


def _language_options() -> list[str]:
    return ["auto", *sorted(WHISPER_LANGUAGES, key=lambda c: WHISPER_LANGUAGES[c])]


def _language_name(code: str) -> str:
    if code == "auto":
        return tr("Not sure / several languages")
    return f"{WHISPER_LANGUAGES[code].title()} ({code})"


def _pick_card(pick: Pick, profile: str, language: str | None, best: bool, index: int) -> None:
    with st.container(border=True):
        title = ("★ " if best else "") + pick_label(pick)
        st.markdown(f"**{title}**" if best else title)
        st.write(tr(pick.why))
        facts = [speed_text(pick, profile), _size_text(pick, profile)]
        st.caption(" · ".join(fact for fact in facts if fact))
        if profile == hardware_profile() and st.button(
            tr("Use this"),
            key=f"guide_use_{index}",
            type="primary" if best else "secondary",
            on_click=apply_pick,
            args=(pick, None if language == "auto" else language),
        ):
            st.rerun()


def _by_language(profile: str, language: str) -> None:
    code = None if language == "auto" else language
    group = group_for(code)
    if group is not OTHER:
        st.caption(tr(group.name))
    for index, pick in enumerate(picks_for(code, profile)):
        _pick_card(pick, profile, language, best=index == 0, index=index)
    if profile != hardware_profile():
        st.caption(tr("This is another computer type; switch back to yours to apply a pick."))


def _overview(profile: str) -> None:
    rows = []
    for group in (*GROUPS, OTHER):
        picks = group.for_profile(profile)
        best, alt = picks[0], picks[1] if len(picks) > 1 else None
        times = speed(best, profile)
        rows.append(
            f"| {tr(group.name)} | {pick_label(best)} | "
            f"{f'{times:g}×' if times else '—'} | {pick_label(alt) if alt else '—'} |"
        )
    st.markdown(
        f"| {tr('Language')} | {tr('Best pick')} | {tr('Speed')} | {tr('Alternative')} |\n"
        "| --- | --- | --- | --- |\n" + "\n".join(rows)
    )
    st.caption(tr("Speed: × real time, measured on an Apple M4 Pro; — = not measured."))


def _engine_languages() -> None:
    engine = st.selectbox(
        tr("Engine"),
        list(ENGINE_LANGUAGES),
        format_func=lambda key: ENGINES[key].label,
        key="guide_lang_engine",
    )
    languages = ENGINE_LANGUAGES[engine]
    st.caption(f"{len(languages)} {tr('languages')}")
    st.write(", ".join(sorted(name.title() for name in languages.values())))


SOURCES = (
    (
        "**Speed** is measured in this project on an Apple M4 Pro (8 performance cores, 24 "
        "GB): its CPU for “CPU only”; for “Mac with Apple chip”, whatever the engine runs "
        "on there by default. A four-core laptop can be several times slower. NVIDIA GPUs "
        "were not measured; there every GPU engine is faster than on a Mac."
    ),
    (
        "**Japanese:** measured here on a 24-minute anime episode with background music "
        "against subtitles: Cohere 2.0 34 %, Qwen3-ASR 40 %, Whisper turbo 45–46 % "
        "character errors."
    ),
    (
        "**English:** Hugging Face Open ASR Leaderboard, average WER over seven datasets: "
        "Cohere Transcribe 2.0 4.4 %, Parakeet v3 6.3 %."
    ),
    ("**Russian and CIS languages:** GigaAM authors' evaluations; the speed is measured here."),
    ("**Chinese, Cantonese, Korean:** reported by the model authors, not measured here."),
)


def _sources() -> None:
    st.markdown("\n".join(f"- {tr(line)}" for line in SOURCES))


def _guide_body(language: str | None) -> None:
    detected = hardware_profile()
    profile = (
        st.segmented_control(
            tr("Computer"),
            PROFILES,
            default=detected,
            format_func=lambda p: tr(PROFILE_LABELS[p]) + (" ✓" if p == detected else ""),
            key="guide_profile",
        )
        or detected
    )
    options = _language_options()
    by_language, overview, resources, engines, sources = st.tabs(
        [
            tr("By language"),
            tr("All languages"),
            tr("Disk and RAM"),
            tr("Engine languages"),
            tr("Where the numbers come from"),
        ]
    )
    with by_language:
        choice = st.selectbox(
            tr("Language of the recording"),
            options,
            index=options.index(language) if language in options else 0,
            format_func=_language_name,
            key="guide_language",
        )
        _by_language(profile, choice)
    with overview:
        _overview(profile)
    with resources:
        _resources(profile)
    with engines:
        _engine_languages()
    with sources:
        _sources()


def open_guide(language: str | None) -> None:
    """Show the guide in a dialog, starting from the sidebar's language."""
    st.dialog(tr("Which model should I choose?"), width="large")(_guide_body)(language)

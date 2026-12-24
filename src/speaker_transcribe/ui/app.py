"""Streamlit recording queue and transcript workspace."""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

import streamlit as st

from speaker_transcribe.ui import media, studio
from speaker_transcribe.ui.formatting import format_duration, format_size
from speaker_transcribe.ui.i18n import locale_key, remember_locale, tr
from speaker_transcribe.ui.library import (
    FORMATS,
    Recording,
    archive,
    load_formats,
    load_library,
    save_formats,
    search_library,
)
from speaker_transcribe.ui.player import render_transcript
from speaker_transcribe.ui.run import (
    is_processing,
    show_last_run,
    start_batch,
    watch_batch,
)
from speaker_transcribe.ui.sidebar import Choices, render_sidebar
from speaker_transcribe.ui.source import render_source

BASIC_MODE_ENV = "SPEAKER_TRANSCRIBE_BASIC"


def main(app_dir: Path) -> None:
    basic_mode = os.environ.get(BASIC_MODE_ENV) == "1"
    st.set_page_config(
        page_title="Speaker Transcribe",
        page_icon="🎙️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    media.set_static_dir(app_dir / "static")
    media.clear_static_previews_once()
    st.html(
        """
    <style>
    [data-testid="stExpandSidebarButton"] {width:auto;gap:.3rem}
    [data-testid="stExpandSidebarButton"]::after {content:"SETTINGS_LABEL";font-size:.95rem}
    .stMainBlockContainer {padding-top:4.5rem;padding-bottom:1rem}
    .stMain h1 {font-size:1.5rem;padding:0;line-height:1.35}
    .st-key-recordingHeading h3 {font-size:1.25rem;line-height:1.4;padding:0;
        overflow-wrap:anywhere}
    .stMain button p {font-size:.875rem}
    .st-key-library button {justify-content:flex-start;text-align:left;overflow-wrap:anywhere}
    .st-key-library button[kind="primary"] {background:#5277ee1a;border-color:#6489ef;
        color:inherit;box-shadow:inset 3px 0 #6489ef}
    .st-key-library button p {text-align:left}
    .st-key-library [class*="st-key-remove_"] button {justify-content:center}
    .st-key-library [class*="st-key-remove_"] button p {font-size:22px;opacity:.72}
    .st-key-library [class*="st-key-remove_"] button:hover {color:#dc3545;background:#dc354513}
    </style>""".replace("SETTINGS_LABEL", tr("Settings"))
    )
    if "recordings" not in st.session_state:
        st.session_state.recordings, st.session_state.read_errors = load_library()
    library = st.session_state.recordings
    state = st.session_state
    if state.get("batch_notice"):
        # Streamlit only applies initial_sidebar_state on the first page load.
        if any(lines for _, _, lines in state.batch_notice) and tuple(
            map(int, st.__version__.split(".")[:2])
        ) >= (1, 58):
            st.html(
                """<script>
                if (!document.querySelector('[data-testid="stExpandSidebarButton"]')) {
                    document.querySelector('[data-testid="stSidebarCollapseButton"] button')
                        ?.click();
                }
                </script>""",
                unsafe_allow_javascript=True,
            )
        state.upload_open = False
        state.history_open = state.get("history_pinned", False)
        state.library_query = ""
    with st.container(horizontal=True, vertical_alignment="center"):
        st.title("◉ Speaker Transcribe · Studio")
        if library:
            st.button(tr("Add recordings"), icon=":material/add:", on_click=_toggle_upload)
            opened = state.get("history_open", False)
            st.button(
                f"{tr('History')} ({len(library)}) " + ("▴" if opened else "▾"),
                icon=":material/history:",
                on_click=_toggle_history,
                key="history_button",
            )
            if opened:
                pinned = state.get("history_pinned", False)
                st.button(
                    tr("Unpin history") if pinned else tr("Pin history"),
                    icon=":material/push_pin:",
                    type="primary" if pinned else "secondary",
                    key="pin_history",
                    on_click=_toggle_pin,
                )
    choices = render_sidebar(basic_mode)
    for message in st.session_state.read_errors:
        st.warning(message)
    if "pending_batch" in st.session_state:
        watch_batch()
    whole = state.pop("whole_run", None)
    if whole and whole[0] in library:
        start_batch([library[whole[0]]], whole[1])
    if library and not state.get("upload_open"):
        st.html("<style>.st-key-uploadBox {display:none}</style>")
    with st.container(key="uploadBox"):
        st.subheader(tr("Add recordings"), anchor=False)
        sources = render_source()
        if sources:
            st.caption(tr("Files in queue") + f" · {len(sources)}  —  " + choices.summary())
            if hint := choices.setup_hint():
                st.info(hint)
        run = st.button(
            tr("Transcribe") + (f" · {len(sources)}" if len(sources) > 1 else ""),
            type="primary",
            icon=":material/play_arrow:",
            use_container_width=True,
            disabled=not sources or not choices.can_run,
        )

    remember_locale()
    if run:
        batch = [Recording(source) for source in sources]
        st.session_state.batch_number = st.session_state.get("batch_number", 0) + 1
        start_batch(batch, choices)
    _show_batch_notice()
    if library:
        _workspace(library, choices)


def _toggle_upload():
    st.session_state.upload_open = not st.session_state.get("upload_open", False)


def _toggle_history():
    state = st.session_state
    state.history_open = not state.get("history_open", False)
    if not state.history_open:
        state.history_pinned = False


def _toggle_pin():
    st.session_state.history_pinned = not st.session_state.get("history_pinned", False)


def _select_recording(uid):
    state = st.session_state
    state.active = uid
    state.history_open = state.get("history_pinned", False)


def _show_batch_notice() -> None:
    results = st.session_state.pop("batch_notice", [])
    if not results:
        return
    failed = sum(bool(error) for _, error, _ in results)
    if len(results) == 1 and not failed:
        name, _, lines = results[0]
        message = f"{name} · {tr('Processing finished')} · {tr('Lines')} {lines}"
    else:
        message = f"{tr('Processing finished')} · {tr('Succeeded')} {len(results) - failed}"
        if failed:
            message += f" · {tr('Failed')} {failed}"
    st.toast(message)


def _display_name(item: Recording) -> str:
    # Streamlit headings and button labels interpret Markdown in filenames.
    return re.sub(r"([\\`*_{}\[\]()<>#!|~])", r"\\\1", (item.title or item.source.name))


def _download(items, selection=None):
    def build():
        return archive(items, selection)

    st.download_button(
        tr("Download ZIP") if selection is not None else tr("Download all · ZIP"),
        build if tuple(map(int, st.__version__.split(".")[:2])) >= (1, 58) else build(),
        "transcripts.zip",
        "application/zip",
        use_container_width=True,
        on_click="ignore",
        icon=":material/download:",
    )


def _apply_formats(selected):
    for uid in selected:
        st.session_state["formats_" + uid] = list(st.session_state.zip_formats)


def _set_common(selected, action):
    state = st.session_state
    if action == "all":
        state.zip_formats = FORMATS.copy()
    elif action == "clear":
        state.zip_formats = []
    _apply_formats(selected)
    try:
        save_formats(state.zip_formats)
        state.pop("formats_error", None)
    except OSError as exc:
        state.formats_error = str(exc)


def _common_formats(selected):
    state = st.session_state
    if "zip_formats" not in state:
        state.zip_formats = load_formats()
    common = state.zip_formats
    st.markdown("**" + tr("Shared formats") + "**")
    st.pills(
        tr("Shared formats"),
        FORMATS,
        selection_mode="multi",
        format_func=str.upper,
        label_visibility="collapsed",
        key="zip_formats",
        on_change=_set_common,
        args=(selected, "pills"),
    )
    with st.container(horizontal=True):
        st.button(tr("Select all"), type="tertiary", on_click=_set_common, args=(selected, "all"))
        st.button(
            tr("Clear selection"), type="tertiary", on_click=_set_common, args=(selected, "clear")
        )
    if "formats_error" in state:
        st.warning(state.formats_error)
    return common


def _choose_archive(library, hits):
    ready = {uid: item for uid, item in library.items() if item.segments}
    labels = {}
    for i, (uid, item) in enumerate(ready.items(), 1):
        name = item.source.name
        alias = item.draft.get("name", "").strip()
        if alias and alias != Path(name).stem:
            name += " → " + alias
        labels[uid] = f"{i:02} · {name}"
    defaults = [uid for uid in hits if uid in ready]
    with st.expander(tr("Include recordings"), expanded=len(defaults) <= 5):
        selected = st.multiselect(
            tr("Include recordings"),
            list(ready),
            default=defaults,
            format_func=labels.get,
            key="zip_files",
            label_visibility="collapsed",
        )
    if not selected:
        st.caption(tr("Select at least one recording."))
        return
    common = _common_formats(selected)
    st.caption(tr("Changing the shared formats resets individual choices."))
    with st.expander(tr("Individual formats")):
        if any(
            set(st.session_state.get("formats_" + uid, common)) != set(common) for uid in selected
        ):
            st.button(tr("Reset individual choices"), on_click=_apply_formats, args=(selected,))
        selection = {}
        with st.container(height=330 if len(selected) > 4 else "content"):
            for uid in selected:
                selection[uid] = st.pills(
                    labels[uid],
                    FORMATS,
                    selection_mode="multi",
                    format_func=str.upper,
                    default=None if "formats_" + uid in st.session_state else common,
                    key="formats_" + uid,
                )
    if not all(selection.values()):
        st.warning(tr("Choose a format for each recording."))
        return
    st.caption(
        f"{tr('Recordings')} · {len(selected)}   /   "
        f"{tr('Files in ZIP')} · {sum(map(len, selection.values()))}"
    )
    _download([ready[uid] for uid in selected], selection)


def _delete_items(items):
    state = st.session_state
    for item in items:
        try:
            item.delete()
        except (OSError, ValueError) as exc:
            st.error(f"{tr('Could not delete recording')} · {exc}")
            return
        state.recordings.pop(item.uid, None)
        for prefix in ("ack_", "save_error_", "formats_", "title_", "editor_"):
            state.pop(prefix + item.uid, None)
        if state.get("active") == item.uid:
            state.active = None
    st.rerun()


def _confirm_delete(item):
    st.text(item.title or item.source.name)
    st.write(tr("Delete the local copy, transcript and edits permanently?"))
    st.caption(tr("Cached previews will be deleted. Your original file is kept."))
    cancel, remove = st.columns(2)
    if cancel.button(tr("Cancel"), use_container_width=True):
        st.rerun()
    if remove.button(
        tr("Delete"), type="primary", key="confirm_" + item.uid, use_container_width=True
    ):
        _delete_items([item])


def _workspace(library: dict[str, Recording], choices: Choices) -> None:
    # Keep both columns mounted so toggling history preserves playback and undo.
    if not st.session_state.get("history_open"):
        st.html("""<style>
        .stMain [data-testid="stColumn"]:has(.st-key-library) {display:none!important}
        .stMain [data-testid="stHorizontalBlock"]:has(.st-key-library)
          > [data-testid="stColumn"]:last-child {width:100%!important;flex:1}
        </style>""")
    left, right = st.columns([1, 3], gap="medium")
    modes = ["Newest first", "By name", "Longest first"]
    order = left.selectbox(
        tr("Sort"),
        modes,
        format_func=tr,
        label_visibility="collapsed",
        key=locale_key("library_sort", modes),
    )

    def sort_key(r):
        if order == modes[1]:
            return (r.title or r.source.name).casefold()
        return -r.duration if order == modes[2] else -r.created

    library = {r.uid: r for r in sorted(library.values(), key=sort_key)}
    if st.session_state.get("active") not in library:
        st.session_state.active = next(iter(library))
    active = st.session_state.active
    with left.container(key="library"):
        query = st.text_input(
            tr("Search recordings"),
            placeholder=tr("Name or transcript"),
            label_visibility="collapsed",
            key="library_query",
        )
        hits = search_library(library, query)
        if query.strip():
            st.caption(f"{tr('Matches')} · {len(hits)} / {len(library)}")
        if any(r.segments for r in library.values()):
            if st.session_state.get("custom_zip"):
                if st.button(
                    tr("Configure ZIP"), icon=":material/download:", use_container_width=True
                ):
                    st.dialog(tr("Archive settings"))(_choose_archive)(library, hits)
            else:
                _download(list(library.values()))
        # Filtering history must never silently change the download target.
        if not hits:
            st.info(tr("No matches. Try another query."))
        day = None
        with st.container(height=480 if len(hits) > 5 else "content"):
            for uid, item in library.items():
                if uid not in hits:
                    continue
                date = datetime.fromtimestamp(item.created).date()
                if order == modes[0] and date != day:
                    day = date
                    st.caption(
                        tr("Today") if day == datetime.now().date() else day.strftime("%d.%m.%Y")
                    )
                entry, remove = st.columns([5, 1], gap="small", vertical_alignment="center")
                if remove.button(
                    "×",
                    key="remove_" + uid,
                    help=tr("Remove recording"),
                    type="tertiary",
                    use_container_width=True,
                ):
                    st.dialog(tr("Remove recording"))(_confirm_delete)(item)
                entry.button(
                    _display_name(item),
                    key=uid,
                    type="primary" if active == uid else "secondary",
                    use_container_width=True,
                    on_click=_select_recording,
                    args=(uid,),
                )
                status = tr("Failed") if item.error else tr("No speech")
                if item.segments:
                    count, lines = item.summary()
                    length = format_duration(item.duration) if item.duration else "—"
                    status = f"{length} · {tr('Speakers:')} {count} · {tr('Lines')} {lines}"
                st.caption(status)
                if hits[uid]:
                    st.text(hits[uid])
        total = sum(r.media_size for r in library.values())
        st.caption(tr("Media on disk") + " · " + format_size(total))
        with st.popover(
            tr("Clear history"), icon=":material/delete_sweep:", use_container_width=True
        ):
            st.write(tr("Delete all recordings, transcripts and edits permanently?"))
            if st.button(tr("Delete all"), type="primary", key="clear_history"):
                _delete_items(list(library.values()))
    item = library[active]
    with right:
        row = st.container(horizontal=True, vertical_alignment="center", key="recordingHeading")
        heading = row.container()
        heading.subheader(_display_name(item), anchor=False)
        retry = st.session_state.pop("retry_line", None)
        if retry and retry[0] == item.uid and item.segments:
            studio.open_tools(item, choices, "Reprocess selection", retry[1])
        with row.popover("•••", key="recording_menu_" + item.uid + item.generation):
            if item.segments and st.button(tr("Compare models"), icon=":material/compare_arrows:"):
                studio.open_tools(item, choices, "Compare models")
            if st.button(tr("Versions"), icon=":material/history:"):
                studio.open_tools(item, choices, "Versions")
            st.divider()
            st.text(item.source.name)
            title = st.text_input(
                tr("Recording title"), item.title or item.source.name, key="title_" + active
            )
            if st.button(tr("Rename"), icon=":material/edit:", disabled=not title.strip()):
                item.title = title.strip()
                item.save()
                st.session_state.active = active
                st.rerun()
            st.divider()
            st.markdown("**" + tr("Reprocess with current settings") + "**")
            st.write(choices.summary())
            if hint := choices.setup_hint():
                st.info(hint)
            st.caption(tr("The current transcript is saved as a version before replacement."))
            slot = st.empty()
            if slot.button(
                tr("Start reprocessing"),
                key="reprocess_" + item.uid + item.generation,
                icon=":material/play_arrow:",
                type="primary",
                disabled=not choices.can_run or is_processing(item.uid),
            ):
                # watch_batch blocks this render until the worker finishes.
                slot.button(
                    tr("Start reprocessing"),
                    key="running_" + item.uid,
                    icon=":material/hourglass_top:",
                    type="primary",
                    disabled=True,
                )
                st.info(tr("Processing this recording…"))
                start_batch([item], choices)
        details = [item.model]
        if item.detector != "off":
            details.append({"gigaam": "GigaAM VAD", "silero": "Silero VAD"}[item.detector])
        completed = (item.timeline or {}).get("completed_at")
        if completed:
            details.append(
                tr("Last updated")
                + " · "
                + datetime.fromtimestamp(completed).strftime("%d.%m.%Y %H:%M:%S")
            )

        heading.caption("  ·  ".join(details))
        if st.session_state.pop("restored_version", None) == item.uid:
            heading.success(tr("Version restored."))
        if item.error:
            if item.segments is not None:
                st.warning(
                    tr("Reprocessing failed. The previous transcript and edits are still shown.")
                )
            st.error(item.error)
        elif "text_changed" in (item.timeline or {}):
            if not item.segments:
                message = tr(
                    "Reprocessing finished. No speech detected. The previous text is in Versions."
                )
            elif item.timeline["text_changed"]:
                message = tr("Reprocessing finished. The updated transcript is shown below.")
            else:
                message = tr("Reprocessing finished. The text is unchanged.")
            heading.success(f"{message} · {tr('Lines')} {len(item.segments or [])}")
            if heading.button(
                tr("Compare with previous version"),
                icon=":material/difference:",
                key="diff_" + item.uid + item.generation,
            ):
                studio.open_tools(item, choices, "Compare with previous version")
        if item.segments:
            render_transcript(item)
        elif not item.error and "text_changed" not in (item.timeline or {}):
            st.warning(tr("No speech detected in the selected fragment."))
        show_last_run(item.timeline)

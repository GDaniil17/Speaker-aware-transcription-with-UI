"""Choosing the recording: an upload or a file on this machine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from speaker_transcribe.ui.i18n import locale_key, tr
from speaker_transcribe.ui.media import MEDIA_EXTS

UPLOAD_TYPES = sorted(ext.lstrip(".") for ext in MEDIA_EXTS)


@dataclass
class Source:
    """The recording picked in the main panel, if any."""

    uploaded: object | None = None  # streamlit UploadedFile
    path: str | None = None

    @property
    def name(self) -> str:
        return self.uploaded.name if self.uploaded is not None else Path(self.path).name


def render_source() -> list[Source]:
    modes = ["Upload files", "Local path"]
    source_key = locale_key("input_source", modes)
    mode = st.segmented_control(
        tr("Source"),
        modes,
        default=None if source_key in st.session_state else "Upload files",
        format_func=tr,
        label_visibility="collapsed",
        key=source_key,
    )
    if mode != "Local path":
        uploaded = st.file_uploader(
            tr("Audio or video file"),
            type=UPLOAD_TYPES,
            label_visibility="collapsed",
            accept_multiple_files=True,
            key=f"uploaded_media_{st.session_state.get('batch_number', 0)}",
        )
        return [Source(uploaded=file) for file in uploaded]

    paths = st.text_area(
        tr("Local files, one path per line"),
        key="picked_paths",
        placeholder="/path/to/recording.mp3",
        height=100,
    )
    default_root = "/data" if Path("/data").is_dir() else str(Path.home())
    with st.expander(f"📂 {tr('Browse files on this machine')}"):
        _file_browser(default_root)
    selected = list(
        dict.fromkeys(
            Path(line.strip()).expanduser() for line in paths.splitlines() if line.strip()
        )
    )
    for path in selected:
        if not path.is_file() or path.suffix.lower() not in MEDIA_EXTS:
            st.error(f"{tr('Check file path and format')} · {path.name}")
            return []
    return [Source(path=str(path)) for path in selected]


def _append_files(key: str):
    state = st.session_state
    paths = state.get("picked_paths", "").splitlines()
    state.picked_paths = "\n".join(dict.fromkeys([*paths, *state[key]]))
    state[key] = []


def _file_browser(start_dir: str) -> None:
    """Server-side folder/file navigator; appends selected files to picked_paths."""
    ss = st.session_state
    cur = Path(ss.get("browse_dir", start_dir)).expanduser()
    if not cur.is_dir():
        cur = Path(start_dir).expanduser()
    ss.browse_dir = str(cur)

    st.caption(f"📂 `{cur}`")

    try:
        entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
    except PermissionError:
        st.error(tr("Permission denied for this folder."))
        return

    dirs = [p for p in entries if p.is_dir() and not p.name.startswith(".")]
    files = [p for p in entries if p.is_file() and p.suffix.lower() in MEDIA_EXTS]

    placeholder = tr("— select a folder or file —")
    up = tr("⬆️  .. (up one level)")
    options = [placeholder, up]
    options += [f"📁 {p.name}" for p in dirs]

    def navigate():
        choice = ss.browse_folder
        if choice == up:
            ss.browse_dir = str(cur.parent)
        elif choice.startswith("📁 "):
            ss.browse_dir = str(cur / choice[2:])
        ss.browse_folder = placeholder

    st.selectbox(tr("Browse"), options, key="browse_folder", on_change=navigate)

    key = f"local_files_{cur}"
    picked = st.multiselect(
        tr("Recordings"),
        [str(p) for p in files],
        format_func=lambda path: Path(path).name,
        key=key,
    )
    st.button(
        tr("Add selected"),
        key=f"add_{cur}",
        disabled=not picked,
        on_click=_append_files,
        args=(key,),
    )

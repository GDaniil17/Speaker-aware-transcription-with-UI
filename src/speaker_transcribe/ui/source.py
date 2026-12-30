"""Choosing the recording: an upload or a file on this machine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import streamlit as st

from speaker_transcribe.ui.files import choose_files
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

    if st.button(tr("Choose files"), key="choose_files", icon=":material/folder_open:"):
        choose_files()
    paths = st.text_area(
        tr("Local files, one path per line"),
        key="picked_paths",
        placeholder="/path/to/recording.mp3",
        height=100,
    )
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

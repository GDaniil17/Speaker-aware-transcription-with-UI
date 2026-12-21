"""On-demand local storage management."""

import hashlib
from pathlib import Path

import streamlit as st

from speaker_transcribe import storage
from speaker_transcribe.model_downloads import active_model_download_task
from speaker_transcribe.ui import media
from speaker_transcribe.ui.formatting import format_size
from speaker_transcribe.ui.i18n import tr


def _size(n: int) -> str:
    return format_size(n) if n >= 1_000_000 else f"{n:,} B"


def _body(previews: Path):
    items = storage.inventory(previews)
    if not items:
        st.info(tr("No cached files found."))
        return
    st.caption(
        tr(
            "Sizes include shared files and all cached revisions. Other apps may use "
            "them. Removing a repository removes all its cached variants. Previews "
            "regenerate on demand. Recordings and transcripts stay intact."
        )
    )
    selected = []
    for category in ("Incomplete downloads", "Preview cache", "Model cache"):
        group = [e for e in items if e.category == category]
        if not group:
            continue
        st.markdown(f"**{tr(category)} · {_size(sum(e.size for e in group))}**")
        for e in group:
            token = hashlib.sha256(repr(e).encode()).hexdigest()
            if st.checkbox(
                f"{tr(e.name)} · {_size(e.size)}", key="storage_" + token, help=str(e.root)
            ):
                selected.append(e)
    batch = st.session_state.get("pending_batch")
    if active_model_download_task() or (batch and any(not f.done() for _, _, f in batch[2])):
        st.info(tr("Wait for downloads and processing to finish."))
        return
    if selected:
        key = hashlib.sha256(repr(selected).encode()).hexdigest()
        confirm = st.checkbox(
            tr("I confirm permanent deletion of the selected files."), key="confirm_" + key
        )
        if st.button(
            tr("Delete selected") + " · " + _size(sum(e.size for e in selected)),
            type="primary",
            disabled=not confirm,
        ):
            try:
                storage.remove(selected, previews)
            except (OSError, RuntimeError) as exc:
                st.error(tr(str(exc)))
                return
            st.rerun()


def open_storage():
    st.dialog(tr("Manage storage"), width="large")(_body)(media.STATIC_DIR)

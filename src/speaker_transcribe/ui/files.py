"""Choosing recordings on this machine: a window with places, folders and files."""

from __future__ import annotations

import os
import re
from pathlib import Path

import streamlit as st

from speaker_transcribe.ui.formatting import format_size
from speaker_transcribe.ui.i18n import tr
from speaker_transcribe.ui.media import MEDIA_EXTS

# Every row is a Streamlit widget, so a huge folder is shown in part.
MAX_ROWS = 300

STYLE = """<style>
.st-key-browsePlaces button, .st-key-browseList button {justify-content:flex-start;
    text-align:left;overflow-wrap:anywhere}
.st-key-browsePlaces button > div {justify-content:flex-start;width:100%}
.st-key-browsePlaces button {padding-left:.75rem}
.st-key-browsePlaces {gap:.15rem;padding:.5rem;min-height:360px;border-radius:.5rem;
    background:rgba(128,132,149,.12)}
.st-key-browseList {gap:.15rem}
</style>"""


def _windows_places() -> list[tuple[str, Path]]:
    """Personal folders may be moved to another disk or OneDrive: ask Windows."""
    import string
    import winreg

    known = [
        ("Movies", "My Video"),
        ("Music", "My Music"),
        ("Documents", "Personal"),
        ("Desktop", "Desktop"),
        ("Downloads", "{374DE290-123F-4565-9164-39C4925E467B}"),
    ]
    found = []
    key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as folders:
        for name, value in known:
            try:
                raw = winreg.QueryValueEx(folders, value)[0]
            except OSError:
                continue
            found.append((name, Path(os.path.expandvars(raw))))
    drives = [Path(f"{letter}:\\") for letter in string.ascii_uppercase]
    return found + [(str(drive), drive) for drive in drives if drive.exists()]


def places() -> list[tuple[str, Path]]:
    """Shortcuts shown on the left; `/data` is where Docker mounts recordings."""
    home = Path.home()
    if os.name == "nt":
        found = [("Home folder", home), *_windows_places()]
    else:
        found = [("Recordings", Path("/data")), ("Home folder", home)]
        found += [(name, home / name) for name in ("Movies", "Videos", "Music")]
        found += [(name, home / name) for name in ("Documents", "Desktop", "Downloads")]
        found += [("Drives", Path("/Volumes")), ("Drives", Path("/media"))]
    return [(name, path) for name, path in found if path.is_dir()]


def list_folder(folder: Path) -> tuple[list[Path], list[tuple[Path, int]]]:
    """Subfolders and (recording, size) pairs; hidden and unreadable entries are left out."""
    folders, files = [], []
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.startswith((".", "$")) or entry.name == "System Volume Information":
                continue
            path = folder / entry.name
            try:
                if entry.is_dir():
                    folders.append(path)
                elif path.suffix.lower() in MEDIA_EXTS and entry.is_file():
                    files.append((path, entry.stat().st_size))
            except OSError:
                continue
    folders.sort(key=lambda path: _natural(path.name))
    files.sort(key=lambda file: _natural(file[0].name))
    return folders, files


def _natural(name: str) -> list:
    """Sort key that puts `track2` before `track10`."""
    parts = re.split(r"(\d+)", name.casefold())
    return [int(part) if index % 2 else part for index, part in enumerate(parts)]


def _plain(name: str) -> str:
    """Labels are Markdown, file names are not."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>])", r"\\\1", name)


def _open_folder(folder: str) -> None:
    st.session_state.browse_dir = st.session_state.browse_path = folder
    st.session_state.browse_error = ""


def _go_to_typed() -> None:
    state = st.session_state
    path = Path(state.browse_path.strip().strip("\"'")).expanduser()
    if path.is_file() and path.suffix.lower() in MEDIA_EXTS:
        _set_picked([str(path)], True)
        path = path.parent
    if path.is_dir():
        _open_folder(str(path.absolute()))
    else:
        state.browse_error = tr("There is no such folder.")


def _set_picked(paths: list[str], on: bool) -> None:
    state = st.session_state
    kept = [path for path in state.browse_picked if path not in paths]
    state.browse_picked = kept + paths if on else kept


def _toggle(path: str) -> None:
    _set_picked([path], st.session_state[f"pick_{path}"])


def _add_picked() -> None:
    state = st.session_state
    before = state.get("picked_paths", "").splitlines()
    state.picked_paths = "\n".join(dict.fromkeys([*before, *state.browse_picked]))


def choose_files() -> None:
    """Open the window; the chosen files are added to `picked_paths`."""
    state = st.session_state
    shortcuts = places()
    start = Path(state.get("browse_dir", ""))
    if not state.get("browse_dir") or not start.is_dir():
        start = shortcuts[0][1] if shortcuts else Path.home()
    _open_folder(str(start))
    state.browse_picked = []
    st.dialog(tr("Recordings on this computer"), width="large")(_window)(shortcuts)


def _window(shortcuts: list[tuple[str, Path]]) -> None:
    state = st.session_state
    here = Path(state.browse_dir)
    st.html(STYLE)
    field, button = st.columns([5, 1], vertical_alignment="bottom")
    field.text_input(
        tr("Folder path"),
        key="browse_path",
        label_visibility="collapsed",
        on_change=_go_to_typed,
    )
    button.button(tr("Go"), key="browse_go", on_click=_go_to_typed, use_container_width=True)
    if state.browse_error:
        st.error(state.browse_error)

    left, right = st.columns([1, 2.6])
    with left, st.container(key="browsePlaces"):
        for index, (name, path) in enumerate(shortcuts):
            st.button(
                _plain(tr(name)),
                key=f"place_{index}",
                type="secondary" if path == here else "tertiary",
                use_container_width=True,
                on_click=_open_folder,
                args=(str(path),),
            )
    with right, st.container(height=360, key="browseList"):
        files = _rows(here)

    count = len(state.browse_picked)
    note, every, add = st.columns([2.4, 1.4, 1.2], vertical_alignment="center")
    note.caption(
        f"{tr('Files selected')} · {count}" if count else tr("Tick recordings in any folders.")
    )
    paths = [str(path) for path, _ in files]
    if paths:
        everything = all(path in state.browse_picked for path in paths)
        every.button(
            tr("Untick this folder") if everything else tr("Tick this folder"),
            key="browse_all",
            use_container_width=True,
            on_click=_set_picked,
            args=(paths, not everything),
        )
    if add.button(
        tr("Add files") + (f" · {count}" if count else ""),
        key="browse_add",
        type="primary",
        disabled=not count,
        use_container_width=True,
        on_click=_add_picked,
    ):
        st.rerun()


def _rows(here: Path) -> list[tuple[Path, int]]:
    """Draw one folder; returns the recordings on screen."""
    if here.parent != here:
        st.button(
            tr("Up one level"),
            key="browse_up",
            type="tertiary",
            icon=":material/arrow_upward:",
            on_click=_open_folder,
            args=(str(here.parent),),
        )
    try:
        folders, files = list_folder(here)
    except PermissionError:
        st.error(tr("Permission denied for this folder."))
        return []
    except OSError:
        st.error(tr("This folder cannot be opened. Is the disk connected?"))
        return []
    total = len(folders) + len(files)
    files = files[:MAX_ROWS]
    folders = folders[: MAX_ROWS - len(files)]
    for path in folders:
        st.button(
            _plain(path.name),
            key=f"folder_{path}",
            type="tertiary",
            icon=":material/folder:",
            on_click=_open_folder,
            args=(str(path),),
        )
    picked = st.session_state.browse_picked
    for path, size in files:
        key = f"pick_{path}"
        st.session_state[key] = str(path) in picked  # a tick survives leaving the folder
        st.checkbox(
            _plain(path.name) + (f" :gray[{format_size(size)}]" if size >= 10**6 else ""),
            key=key,
            on_change=_toggle,
            args=(str(path),),
        )
    if not files:
        st.caption(tr("No audio or video in this folder."))
    if total > len(files) + len(folders):
        st.caption(f"{tr('Not everything is shown. Type a path above to go further.')} ({total})")
    return files

"""The window for choosing recordings on this machine."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from speaker_transcribe.ui import files

APP = """
import streamlit as st
from speaker_transcribe.ui import files

st.session_state.setdefault("open", True)
if st.session_state.open:
    st.session_state.open = False
    files.choose_files()
elif "browse_dir" in st.session_state:  # AppTest reruns the page, not the dialog alone
    files._window(files.places())
st.text_area("paths", key="picked_paths")
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in ("one.wav", "two.MP3", "notes.txt", ".hidden.wav", "Music/song *live*.flac"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"0")
    (tmp_path / ".cache").mkdir()
    monkeypatch.setattr(files, "places", lambda: [("Home folder", tmp_path)])
    return tmp_path


@pytest.fixture
def app(home):
    app = AppTest.from_string(APP, default_timeout=30).run()
    assert not app.exception, app.exception
    return app


def test_only_recordings_and_visible_folders_are_listed(home):
    folders, found = files.list_folder(home)
    assert [path.name for path in folders] == ["Music"]
    assert [path.name for path, _ in found] == ["one.wav", "two.MP3"]


def test_numbers_in_names_are_ordered_as_numbers(tmp_path):
    for name in ("part10.wav", "part2.wav", "Part1.wav", "10.wav", "9.wav"):
        (tmp_path / name).touch()
    _, found = files.list_folder(tmp_path)
    names = [path.name for path, _ in found]
    assert names == ["9.wav", "10.wav", "Part1.wav", "part2.wav", "part10.wav"]


def test_files_from_several_folders_join_the_typed_ones(app, home):
    one, song = str(home / "one.wav"), str(home / "Music" / "song *live*.flac")
    app.text_area(key="picked_paths").set_value(one).run()
    assert app.button(key="browse_add").disabled
    app.checkbox(key=f"pick_{one}").check().run()
    app.button(key=f"folder_{home / 'Music'}").click().run()
    app.checkbox(key=f"pick_{song}").check().run()
    app.button(key="browse_up").click().run()
    assert app.checkbox(key=f"pick_{one}").value  # still ticked after coming back
    app.button(key="browse_add").click().run()
    assert not app.exception
    assert app.text_area(key="picked_paths").value.splitlines() == [one, song]


def test_whole_folder_is_ticked_and_unticked(app, home):
    app.button(key="browse_all").click().run()
    assert all(box.value for box in app.checkbox) and len(app.checkbox) == 2
    app.button(key="browse_all").click().run()
    assert not any(box.value for box in app.checkbox)
    assert app.button(key="browse_add").disabled


def test_typed_path_opens_a_folder_or_ticks_a_file(app, home):
    song = home / "Music" / "song *live*.flac"
    app.text_input(key="browse_path").set_value(f'"{song}"').run()
    assert app.session_state.browse_dir == str(home / "Music")
    assert app.checkbox(key=f"pick_{song}").value
    app.text_input(key="browse_path").set_value(str(home / "missing")).run()
    assert app.error[0].value == "There is no such folder."
    assert app.session_state.browse_dir == str(home / "Music")


def test_unreadable_folder_explains_itself_and_lets_go_up(app, home, monkeypatch):
    def denied(folder):
        raise PermissionError(folder)

    monkeypatch.setattr(files, "list_folder", denied)
    app.run()
    assert app.error[0].value == "Permission denied for this folder."
    assert app.button(key="browse_up")


def test_huge_folder_is_shown_in_part(home, monkeypatch):
    monkeypatch.setattr(files, "MAX_ROWS", 1)
    app = AppTest.from_string(APP, default_timeout=30).run()
    assert len(app.checkbox) == 1
    assert any("Not everything is shown" in note.value for note in app.caption)


def test_places_exist(monkeypatch, tmp_path):
    (tmp_path / "Downloads").mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if files.os.name != "nt":
        names = [name for name, _ in files.places()]
        assert "Downloads" in names and "Desktop" not in names
    assert all(path.is_dir() for _, path in files.places())

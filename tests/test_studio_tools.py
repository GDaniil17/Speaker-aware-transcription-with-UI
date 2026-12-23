"""Non-destructive editing, on-demand comparison and document exports."""

from dataclasses import replace
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from speaker_transcribe.documents import docx, markdown
from speaker_transcribe.transcript import TranscriptSegment
from speaker_transcribe.ui import run, studio
from speaker_transcribe.ui.library import Recording, archive, load_library
from speaker_transcribe.ui.source import Source


@pytest.fixture
def recording(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    src = tmp_path / "sample.wav"
    src.write_bytes(b"fixture")
    item = Recording(
        Source(path=str(src)),
        segments=[TranscriptSegment(i, i + 1, "A", f"Line {i}") for i in range(3)],
        model="original",
    )
    item.save()
    item.edit(
        {
            "name": "Test",
            "rev": "first",
            "speakers": [{"key": "B", "name": "Анна & Co"}],
            "changes": {"0": {"text": "Edited"}, "1": {"spk": "B"}},
        }
    )
    return item


def test_restore_never_drops_edits_or_copies_audio(recording):
    item = recording
    original = item.edited_segments()
    studio.apply_clip(item, 1, 1, [{"start": 0.8, "end": 2.1, "text": "Changed"}], "model")
    patched = item.edited_segments()
    assert patched[0] == original[0] and patched[2] == original[2]
    assert patched[1] == TranscriptSegment(1, 2, "Анна & Co", "Changed")
    current = load_library()[0][item.uid]
    assert current.edited_segments() == patched
    current.publish(current.previous(current.versions()[0]))
    restored = load_library()[0][item.uid]
    assert restored.edited_segments() == original
    assert restored.previous(restored.versions()[0]).edited_segments() == patched
    assert len(list(item.folder.rglob("*.wav"))) == 1


def test_snapshot_write_failure_does_not_replace_recording(recording, monkeypatch):
    def fail():
        raise OSError("disk full")

    monkeypatch.setattr(recording, "checkpoint", fail)
    with pytest.raises(OSError):
        recording.publish(replace(recording, segments=[]))
    assert load_library()[0][recording.uid].edited_segments() == recording.edited_segments()


def test_no_speech_not_applied(recording):
    with pytest.raises(ValueError):
        studio.apply_clip(recording, 0, 1, [], "empty")
    assert not recording.versions()


def test_reprocessing_settings_exclude_credentials(recording, monkeypatch):
    monkeypatch.setattr(run, "run_pipeline", lambda *a, **kw: recording.segments)
    settings = run.Settings(input_path=recording.source.path, hf_token="fixture-secret")
    pool = run.WorkerPool(1)
    try:
        run._execute(pool, recording, settings, run._LiveStatus())
    finally:
        pool.close()
    assert not recording.error
    assert recording.settings["engine"] == "whisper"
    assert recording.versions()
    for path in recording.folder.rglob("*.json"):
        assert "fixture-secret" not in path.read_text(encoding="utf-8")


def test_document_exports_use_latest_speaker_text_and_escape_markup(recording):
    rows = recording.edited_segments()
    rows[0].text = "<ok> &\nтест\x00"
    with ZipFile(BytesIO(docx(rows))) as package:
        for path in package.namelist():
            ElementTree.fromstring(package.read(path))
        body = ElementTree.fromstring(package.read("word/document.xml"))
        assert "<ok> &тест" in "".join(body.itertext())
        assert "Анна & Co" in "".join(body.itertext())
    assert "Анна" not in markdown(rows, False)
    with ZipFile(BytesIO(archive([recording], {recording.uid: ["md", "docx"]}))) as z:
        assert set(z.namelist()) == {"Test.md", "Test.docx"}
        assert "### Анна & Co" in z.read("Test.md").decode()
        assert "Edited" in z.read("Test.md").decode()


def test_preview_only_processes_requested_seconds(recording, monkeypatch):
    original = recording.edited_segments()

    def process(settings):
        assert (settings.start, settings.duration, settings.diarize) == (1, 1, False)
        return [TranscriptSegment(1, 2, "Speaker 1", "new")]

    monkeypatch.setattr(studio, "run_pipeline", process)
    preview = studio.recognize(recording, {"start": 15, "duration": 13, "diarize": True}, 1, 2)
    assert preview["rows"][0]["text"] == "new"
    assert recording.edited_segments() == original
    assert not recording.versions()


def test_error_rate_requires_reference():
    assert studio.word_error_rate("", "hello") is None
    assert studio.word_error_rate("Привет, мир!", "привет мир") == 0
    assert studio.word_error_rate("one two", "one three") == 0.5


def test_annotations_survive_retry_and_reload(recording):
    item = recording
    item.draft["changes"]["1"].update(note="Check name", star=True)
    item.draft["changes"]["0"].update(note="Keep me")
    studio.apply_clip(
        item,
        1,
        1,
        [{"start": 1.0, "end": 2.0, "text": "Changed", "words": [[1.2, 1.8, "Changed"]]}],
        "demo",
    )
    rows = item.draft["rows"]
    assert rows[0]["note"] == "Keep me"
    assert rows[1]["star"] and rows[1]["note"] == "Check name"
    assert item.edited_segments()[1].words == [[1.2, 1.8, "Changed"]]


def test_timing_for_repeated_words():
    row = TranscriptSegment(1, 4, "Anna", "Один, один!", [(1, 1.8, "Один"), (3, 3.8, " один")])
    assert studio.word_bounds(row, 6, 11) == (3, 3.8)
    assert studio.word_bounds(row, 0, 9) == (1, 3.8)
    assert studio.word_bounds(replace(row, text="Другой текст"), 1, 6) is None


def test_revision_changes():
    from speaker_transcribe.ui.revision_diff import changes, highlight

    old = [TranscriptSegment(i, i + 1, "A", str(i)) for i in range(6)]
    new = [
        old[0],
        replace(old[2], text="new"),
        replace(old[3], speaker="B"),
        replace(old[4], start=4.2),
        old[5],
        TranscriptSegment(6, 7, "B", "added"),
    ]
    assert list(changes(old, new)) == [
        ("Removed", old[1], None),
        ("Changed", old[2], new[1]),
        ("Changed", old[3], new[2]),
        ("Timing only", old[4], new[3]),
        ("Added", None, new[5]),
    ]
    assert not list(changes(old, old))
    left, right = highlight("Hello <script>", "Hello world")
    assert "<del" in left and "<script>" not in left and "&lt;" in left
    assert "<ins" in right and "world" in right


def test_diff_dialog_restores_exact_preprocessing_version(recording):
    from streamlit.testing.v1 import AppTest

    original = recording.edited_segments()
    recording.publish(
        replace(
            recording,
            segments=[TranscriptSegment(0, 3, "C", "New result")],
            draft={},
            timeline={"text_changed": True, "steps": [], "total": 1},
        )
    )
    recording.checkpoint()

    def workspace_page():
        import streamlit as st

        from speaker_transcribe.ui.studio import open_tools

        if "restored_version" not in st.session_state:
            open_tools(st.session_state.item, None, "Compare with previous version")

    app = AppTest.from_function(workspace_page, default_timeout=30)
    app.session_state.item = recording
    app.run()
    assert not app.exception
    next(b for b in app.button if b.label == "Restore version").click().run()
    assert not app.exception
    restored = load_library()[0][recording.uid]
    assert restored.edited_segments() == original
    assert restored.previous(restored.versions()[0]).edited_segments()[0].text == "New result"

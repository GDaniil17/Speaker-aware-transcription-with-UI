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
        assert "fixture-secret" not in path.read_text()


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

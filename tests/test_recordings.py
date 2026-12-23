"""Queue isolation, speech-only inference and original media timing."""

import wave
from contextlib import nullcontext
from io import BytesIO

import pytest

from speaker_transcribe import pipeline, silence
from speaker_transcribe.audio import wav_duration
from speaker_transcribe.config import Settings
from speaker_transcribe.ui import app
from speaker_transcribe.ui import run as ui_run
from speaker_transcribe.ui.source import Source
from speaker_transcribe.worker import WorkerPool


def test_speech_regions_preserve_source_times_and_turns(tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(bytes(32000 * 12))
    calls = []

    def recognize(piece, settings, diar, *_):
        calls.append((wav_duration(piece), diar[0]["start"], settings.vad_filter))
        return [(0.25, 1, "Speaker 1", "hello")]

    monkeypatch.setattr(pipeline, "transcription_runner", lambda _: nullcontext(recognize))
    monkeypatch.setattr(silence, "speech_regions", lambda *_: [(1, 3), (9, 12)])
    settings = Settings(start=30, silence_filter="gigaam")
    turns = [{"start": 9, "end": 11, "speaker": "A"}]
    regions = pipeline._detect_speech(path, settings, None)
    segments = pipeline._transcribe_all(path, settings, turns, {}, None, regions=regions)
    assert calls == [(2, 8, False), (3, 0, False)]
    result = pipeline._finish(segments, settings, None)
    assert [(s.start, s.end) for s in result] == [(31.25, 32), (39.25, 40)]


def test_no_speech_skips_recognizer(monkeypatch):
    monkeypatch.setattr(pipeline, "prepare_audio", lambda *args, **kwargs: None)
    monkeypatch.setattr(silence, "speech_regions", lambda *_: [])
    monkeypatch.setattr(pipeline, "transcription_runner", lambda _: pytest.fail("unexpected ASR"))
    settings = Settings(silence_filter="silero")
    assert pipeline.run_pipeline(settings) == []


def test_failed_upload_does_not_replace_another_result(monkeypatch, tmp_path):
    from pathlib import Path

    items = []
    paths = []

    def run(settings, **kwargs):
        path = Path(settings.input_path)
        paths.append(path)
        if path.read_bytes() == b"bad":
            raise RuntimeError("bad input")
        return [pipeline.TranscriptSegment(1, 2, "A", "ok")]

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path))
    monkeypatch.setattr(ui_run, "run_pipeline", run)
    pool = WorkerPool()
    for data in (b"bad", b"yes"):
        upload = BytesIO(data)
        upload.name = "meeting.part.1.wav"
        upload.size = len(data)
        item = app.Recording(Source(uploaded=upload))
        item.save()
        ui_run._execute(pool, item, Settings(input_path=item.source.path), ui_run._LiveStatus())
        items.append(item)
    first, second = items
    assert first.uid != second.uid and first.error and not second.error
    assert second.segments[0].text == "ok"
    assert Path(second.preview().payload).read_bytes() == b"yes"
    assert len(set(paths)) == 2
    assert all(path.exists() for path in paths)
    pool.close()


def test_library_reopens_edits_and_exports_duplicates(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from speaker_transcribe.ui.library import Recording, archive, load_library

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    path = tmp_path / "meeting.wav"
    path.write_bytes(b"audio")
    for include in (True, False):
        item = Recording(
            Source(path=str(path)), segments=[pipeline.TranscriptSegment(1, 2, "A", "old")]
        )
        item.save()
        item.edit(
            {
                "name": "Итог.txt",
                "include": include,
                "changes": {"0": {"spk": "B", "text": "edited"}},
                "speakers": [{"key": "B", "name": "Анна", "color": "#ffffff"}],
            }
        )
    path.unlink()
    items, errors = load_library()
    assert not errors and len(items) == 2
    for restored in items.values():
        assert restored.preview().size == 5
        assert restored.draft["speakers"][0]["color"] == "#ffffff"
    with ZipFile(BytesIO(archive(items.values()))) as z:
        assert len(z.namelist()) == 8
        assert {z.read(n).decode() for n in ("Итог.txt", "Итог (2).txt")} == {
            "[Анна]\nedited\n",
            "edited\n",
        }
        assert all(b"edited" in z.read(n) for n in z.namelist())


def test_search_and_custom_archive_use_edited_text_and_recording_ids():
    from zipfile import ZipFile

    from speaker_transcribe.ui.library import Recording, archive, search_library

    items = [
        Recording(
            Source(path="Встреча.wav"), segments=[pipeline.TranscriptSegment(1, 2, "A", "old")]
        )
        for _ in range(3)
    ]
    first, second, third = items
    first.draft = {"name": "Итоги", "changes": {"0": {"text": "Обсудим запуск проекта"}}}
    library = {item.uid: item for item in items}
    assert list(search_library(library, "  ЗАПУСК ")) == [first.uid]
    assert list(search_library(library, "итоги")) == [first.uid]
    assert list(search_library(library, "OLD")) == [second.uid, third.uid]
    assert len(search_library(library, "встреча")) == 3
    assert not search_library(library, "missing")
    with ZipFile(BytesIO(archive(items, {first.uid: ["txt", "srt"], second.uid: ["json"]}))) as z:
        assert set(z.namelist()) == {"Итоги.txt", "Итоги.srt", "Встреча.json"}
        assert "запуск" in z.read("Итоги.txt").decode()


def test_shared_formats_allow_independent_overrides(monkeypatch):
    from types import SimpleNamespace

    class State(dict):
        zip_formats = ["txt", "srt"]

    state = State(formats_other=["vtt"])
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=state))
    selected = [str(i) for i in range(50)]
    app._apply_formats(selected)
    state["formats_0"].append("json")
    assert state["formats_1"] == state.zip_formats == ["txt", "srt"]
    app._apply_formats(selected)
    assert state["formats_0"] == ["txt", "srt"]
    assert state["formats_other"] == ["vtt"]


def test_common_formats_survive_restart_and_clear(tmp_path, monkeypatch):
    from speaker_transcribe.ui.library import load_formats, save_formats

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    assert load_formats() == ["txt"]
    save_formats(["srt", "json"])
    assert load_formats() == ["srt", "json"]
    save_formats([])
    assert load_formats() == []
    (tmp_path / "library" / "formats.json").write_text('["invalid"]')
    assert load_formats() == ["txt"]


def test_split_rows_drive_search_stats_and_archive_after_reload(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from speaker_transcribe.ui.library import Recording, archive, load_library, search_library

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    path = tmp_path / "demo.wav"
    path.write_bytes(b"fixture")
    item = Recording(
        Source(path=str(path)), segments=[pipeline.TranscriptSegment(0, 4, "A", "old")]
    )
    item.title = "Renamed"
    item.save()
    assert item.summary() == (1, 1)
    item.edit(
        {
            "rows": [
                {"start": 0, "end": 1.5, "spk": "A", "text": "Hello"},
                {"start": 1.5, "end": 4, "spk": "B", "text": "Reply"},
            ]
        }
    )
    assert item.summary() == (2, 2)
    items, errors = load_library()
    assert not errors
    assert search_library(items, "reply") == {item.uid: "Reply"}
    assert search_library(items, "renamed") == {item.uid: ""}
    assert not search_library(items, "old")
    with ZipFile(BytesIO(archive(items.values()))) as z:
        srt = z.read("demo.srt").decode()
        assert "00:00:01,500 --> 00:00:04,000" in srt and "[B] Reply" in srt


def test_delete_removes_only_managed_data_and_its_cache(tmp_path, monkeypatch):
    from speaker_transcribe.ui import media, waveform
    from speaker_transcribe.ui.library import Recording, load_library, save_formats

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    monkeypatch.setattr(media, "STATIC_DIR", tmp_path)
    save_formats(["srt"])
    source = tmp_path / "same.wav"
    source.write_bytes(b"fixture")
    first, second = [Recording(Source(path=str(source))) for _ in range(2)]
    for item in (first, second):
        item.save()
        item.edit({"name": "notes"})
    key = media._preview_key(first.preview())
    files = [tmp_path / f"preview_{key}.{ext}" for ext in ("mp3", "part.mp3", "audio.mp4", "wav")]
    for path in files:
        path.touch()
    cleared = []
    monkeypatch.setattr(waveform._extract, "clear", lambda *args: cleared.append(args))
    first.delete()
    assert not first.folder.exists() and not any(p.exists() for p in files)
    assert source.read_bytes() == b"fixture"
    assert (second.folder / "edits.json").exists()
    assert (second.folder.parent / "formats.json").exists()
    assert list(load_library()[0]) == [second.uid]
    assert cleared[0][0].parent == first.folder


def test_reprocessing_preserves_failed_result_and_replaces_success(tmp_path, monkeypatch):
    from speaker_transcribe.ui.library import Recording, load_library

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    source = tmp_path / "test.wav"
    source.write_bytes(b"fixture")
    item = Recording(
        Source(path=str(source)),
        segments=[pipeline.TranscriptSegment(0, 2, "A", "old")],
        model="old",
    )
    item.save()
    item.edit({"changes": {"0": {"text": "corrected"}}})
    pool = WorkerPool()
    settings = Settings(input_path=item.source.path, whisper_model="tiny")

    def fail(*args, **kwargs):
        raise RuntimeError("failed")

    monkeypatch.setattr(ui_run, "run_pipeline", fail)
    try:
        ui_run._execute(pool, item, settings, ui_run._LiveStatus())
        assert load_library()[0][item.uid].edited_segments()[0].text == "corrected"
        monkeypatch.setattr(
            ui_run, "run_pipeline", lambda *a, **kw: [pipeline.TranscriptSegment(0, 3, "B", "new")]
        )
        ui_run._execute(pool, item, settings, ui_run._LiveStatus())
        restored = load_library()[0][item.uid]
        assert restored.edited_segments()[0].text == "new"
        assert not restored.error and not restored.draft and restored.model == "tiny"
        assert restored.timeline["text_changed"] is True
        item.edit({"changes": {"0": {"text": "corrected"}}})
        monkeypatch.setattr(
            ui_run,
            "run_pipeline",
            lambda *a, **kw: [pipeline.TranscriptSegment(0, 4, "A", "corrected")],
        )
        ui_run._execute(pool, item, settings, ui_run._LiveStatus())
        assert load_library()[0][item.uid].timeline["text_changed"] is False
    finally:
        pool.close()


def test_processing_guard_tracks_only_unfinished_recording(monkeypatch):
    from concurrent.futures import Future
    from types import SimpleNamespace

    pending, done = Future(), Future()
    done.set_result(None)
    monkeypatch.setattr(
        ui_run,
        "st",
        SimpleNamespace(
            session_state={
                "pending_batch": (
                    [],
                    2,
                    [
                        (SimpleNamespace(uid="a"), None, pending),
                        (SimpleNamespace(uid="b"), None, done),
                    ],
                )
            }
        ),
    )
    assert ui_run.is_processing("a")
    assert not ui_run.is_processing("b")
    assert not ui_run.is_processing("other")


def test_chunk_progress_keeps_phase_clock(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(ui_run.time, "monotonic", lambda: clock[0])
    live = ui_run._LiveStatus()
    live.progress("Transcribing · chunk 1/684", 0.01, None)
    clock[0] = 220.0
    live.progress("Transcribing · chunk 485/684", 0.73, None)
    assert live._phase_started == 100.0
    assert clock[0] - live._phase_started == 120.0
    live.progress("Diarizing · embeddings", 0.2, None)
    assert live._phase_started == 220.0

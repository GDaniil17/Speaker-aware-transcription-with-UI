"""The Streamlit page renders in both interface languages and in basic mode."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from speaker_transcribe.transcript import TranscriptSegment
from speaker_transcribe.ui.player import player_html

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def _isolated_previews(tmp_path, monkeypatch):
    """AppTest must not open real recordings or clear live browser previews."""
    from speaker_transcribe.ui import media

    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    monkeypatch.setattr(media, "set_static_dir", lambda path: None)
    monkeypatch.setattr(media, "STATIC_DIR", tmp_path / "static")


def _run(monkeypatch, basic: bool = False) -> AppTest:
    if basic:
        monkeypatch.setenv("SPEAKER_TRANSCRIBE_BASIC", "1")
    else:
        monkeypatch.delenv("SPEAKER_TRANSCRIBE_BASIC", raising=False)
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return app


def test_page_renders_in_english(monkeypatch):
    app = _run(monkeypatch)
    assert "Studio" in app.title[0].value
    assert app.sidebar.selectbox(key="preset").value == "Custom"
    transcribe = next(b for b in app.button if "Transcribe" in b.label)
    assert transcribe.disabled  # nothing to transcribe yet


def test_switching_to_russian_translates_the_page(monkeypatch):
    app = _run(monkeypatch)
    app.sidebar.selectbox(key="ui_language").set_value("RU").run()
    assert not app.exception, app.exception
    assert app.sidebar.selectbox(key="preset").label == "Пресет"


def test_basic_mode_offers_whisper_only(monkeypatch):
    app = _run(monkeypatch, basic=True)
    engine = app.sidebar.selectbox(key="engine_select")
    assert engine.options == ["Whisper"]
    assert app.sidebar.toggle(key="diarize").disabled


@pytest.mark.parametrize("text", ["</script><b>x</b>", "a < b && c > d"])
def test_transcript_text_cannot_break_out_of_the_player_script(text):
    html = player_html(None, False, [TranscriptSegment(0.0, 1.0, "Speaker 1", text)])
    script = html.split("<script>", 1)[1]
    assert script.count("</script>") == 1  # only the real closing tag


def test_gigaam_offers_a_version_choice(monkeypatch):
    app = _run(monkeypatch)
    app.sidebar.selectbox(key="engine_select").set_value("gigaam").run()
    assert not app.exception, app.exception
    version = app.sidebar.radio(key="gigaam_version")
    assert version.value == "v4"
    v4_models = app.sidebar.selectbox(key="model_gigaam_v4")
    assert v4_models.value == "gigaam-v4-rnnt"
    assert len(v4_models.options) == 2

    version.set_value("multilingual-v2").run()
    assert not app.exception, app.exception
    ml_models = app.sidebar.selectbox(key="model_gigaam_multilingual-v2")
    assert ml_models.options == ["gigaam-multilingual-v2-rnnt"]
    languages = app.sidebar.selectbox(key="language_gigaam_EN").options
    assert len(languages) == 22 and "Kazakh (kk)" in languages  # 21 + auto

    version = app.sidebar.radio(key="gigaam_version")
    version.set_value("v3").run()
    assert version.value == "v3"
    v3_models = app.sidebar.selectbox(key="model_gigaam_v3")
    assert v3_models.value == "gigaam-v3-e2e-rnnt"
    assert all("-v3-" in m for m in v3_models.options)

    app.sidebar.radio(key="gigaam_version").set_value("v2").run()
    assert not app.exception, app.exception
    v2_models = app.sidebar.selectbox(key="model_gigaam_v2")
    assert v2_models.options == ["gigaam-v2-rnnt", "gigaam-v2-ctc"]


def test_presets_change_live_controls(monkeypatch, caplog):
    from streamlit.elements.lib import policies

    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    app = _run(monkeypatch)
    for name, maximum in [("Interview", 2), ("Meeting", 8)]:
        app.sidebar.selectbox(key="preset").set_value(name).run()
        assert not app.exception
        assert app.sidebar.toggle(key="diarize").value
        assert app.sidebar.number_input(key="min_speakers").value == 2
        assert app.sidebar.number_input(key="max_speakers").value == maximum
        assert app.sidebar.selectbox(key="silence_filter").value == "silero"
    app.sidebar.number_input(key="max_speakers").set_value(4).run()
    assert app.sidebar.selectbox(key="preset").value == "Custom"
    app.sidebar.selectbox(key="preset").set_value("Lecture").run()
    assert not app.sidebar.toggle(key="diarize").value
    assert app.sidebar.selectbox(key="silence_filter").value == "silero"
    assert "was created with a default value" not in caplog.text


def test_long_waveform_keeps_tail_and_bounds_size():
    from io import BytesIO

    import numpy as np

    from speaker_transcribe.ui.waveform import MAX_PEAKS, _peaks

    data = np.zeros(80 * MAX_PEAKS * 2 + 23, dtype="<i2")
    data[0] = -32768
    data[-1] = 16384
    peaks = _peaks(BytesIO(data.tobytes()))
    assert len(peaks) <= 2 * MAX_PEAKS
    assert peaks[0] == 255 and peaks[-1] > 170
    assert not any(peaks[1:-1])
    assert _peaks(BytesIO(bytes(160))) == [0]


def test_local_multiselect_adds_to_queue_without_duplicates(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEAKER_LIBRARY", str(tmp_path / "library"))
    files = [str(tmp_path / name) for name in ("one.wav", "two.mp3", "three.wav")]
    for path in files:
        Path(path).touch()
    app = _run(monkeypatch)
    app.session_state.browse_dir = str(tmp_path)
    app.segmented_control[0].set_value("Local path").run()
    app.text_area(key="picked_paths").set_value(files[0]).run()
    app.multiselect(key=f"local_files_{tmp_path}").set_value(files).run()
    app.button(key=f"add_{tmp_path}").click().run()
    assert not app.exception
    assert app.text_area(key="picked_paths").value.splitlines() == files
    assert any("Transcribe · 3" in button.label for button in app.button)


def test_file_workers_default_auto_and_manual(monkeypatch):
    from speaker_transcribe.ui import sidebar

    # The picker offers one entry per usable core; pin it so small CI runners agree.
    monkeypatch.setattr(sidebar, "max_file_workers", lambda: 8)
    app = _run(monkeypatch)
    picker = app.sidebar.selectbox(key="file_workers")
    assert picker.value == 0
    assert picker.options[:3] == ["Auto", "Sequential", "2"]
    for value in (1, 2, 4, 0):
        app.sidebar.selectbox(key="file_workers").set_value(value).run()
        assert not app.exception
        assert app.sidebar.selectbox(key="file_workers").value == value


def test_cpu_thread_range_and_cuda_selection(monkeypatch):
    from speaker_transcribe.ui import sidebar

    monkeypatch.setattr(sidebar, "_cuda_devices", lambda: ["Test GPU", "Second GPU"])
    monkeypatch.setattr(sidebar.os, "cpu_count", lambda: 12)
    app = _run(monkeypatch)
    app.sidebar.toggle(key="manual_cpu").set_value(True).run()
    app.sidebar.number_input(key="hardware_threads").set_value(12).run()
    assert app.sidebar.number_input(key="hardware_threads").max == 12
    app.sidebar.selectbox(key="recognition_device").set_value("cuda:1").run()
    assert not app.exception
    assert "CUDA 1 · Second GPU" in app.sidebar.selectbox(key="recognition_device").options


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        ("4", 4),
        ("auto", 0),
        ("Автоматически", 0),
        ("Sequential", 1),
        ("99", 6),
        ("invalid", 0),
        (None, 0),
        (-2, 0),
    ],
)
def test_file_workers_migrates_existing_session(monkeypatch, saved, expected):
    from speaker_transcribe.ui import sidebar

    monkeypatch.setattr(sidebar, "max_file_workers", lambda: 6)
    app = AppTest.from_file(APP, default_timeout=60)
    app.session_state.file_workers = saved
    app.run()
    assert not app.exception
    assert app.sidebar.selectbox(key="file_workers").value == expected


def test_focus_history_and_pin(monkeypatch, tmp_path):
    from speaker_transcribe.ui.library import Recording
    from speaker_transcribe.ui.source import Source

    items = {
        key: Recording(Source(path=str(tmp_path / key)), uid=key) for key in ("a.wav", "b.wav")
    }
    monkeypatch.setattr("speaker_transcribe.ui.app.load_library", lambda: (items, []))
    app = _run(monkeypatch)
    app.button(key="history_button").click().run()
    assert app.button(key="pin_history").label == "Pin history"
    app.button(key="pin_history").click().run()
    assert app.button(key="pin_history").label == "Unpin history"
    app.button(key="a.wav").click().run()
    assert app.session_state.history_open
    app.text_input(key="library_query").set_value("missing").run()
    assert app.session_state.active == "a.wav"
    app.text_input(key="library_query").set_value("").run()
    app.button(key="pin_history").click().run()
    app.button(key="b.wav").click().run()
    assert not app.exception
    assert not app.session_state.history_open
    assert app.session_state.active == "b.wav"


def test_speaker_setup_follows_selected_model(monkeypatch):
    from speaker_transcribe.ui import sidebar

    monkeypatch.setattr(sidebar, "diarization_model_cached", lambda _: False)
    monkeypatch.setattr(sidebar, "get_hf_token", lambda: "")
    monkeypatch.setattr(sidebar, "engine_available", lambda _: True)
    monkeypatch.setattr(sidebar, "model_is_cached", lambda *args: True)
    app = _run(monkeypatch)
    app.sidebar.toggle(key="diarize").set_value(True).run()
    assert app.sidebar.text_input(key="hf_token_input").value == ""
    assert any("Speaker count · 2–5" in e.label for e in app.sidebar.expander)
    app.sidebar.number_input(key="min_speakers").set_value(6).run()
    assert any("Minimum cannot" in e.value for e in app.sidebar.error)
    app.sidebar.selectbox(key="speaker_method").set_value("nemotron").run()
    assert not app.exception
    assert not any(t.key == "hf_token_input" for t in app.sidebar.text_input)
    assert not any(n.key == "min_speakers" for n in app.sidebar.number_input)
    assert any("Up to 8 speakers" in c.value for c in app.sidebar.caption)
    assert not app.sidebar.error
    app.sidebar.toggle(key="diarize").set_value(False).run()
    app.sidebar.toggle(key="diarize").set_value(True).run()
    assert app.sidebar.selectbox(key="speaker_method").value == "nemotron"
    app.sidebar.selectbox(key="speaker_method").set_value("pyannote").run()
    assert app.sidebar.number_input(key="min_speakers").value == 6
    app.sidebar.selectbox(key="speaker_method").set_value("nemotron").run()
    app.sidebar.selectbox(key="ui_language").set_value("RU").run()
    assert any("до 8 говорящих" in c.value for c in app.sidebar.caption)
    assert not app.exception


def test_cached_pyannote_only_shows_status_when_enabled(monkeypatch):
    from speaker_transcribe.ui import sidebar

    monkeypatch.setattr(sidebar, "diarization_model_cached", lambda _: True)
    app = _run(monkeypatch)
    assert any("Ready offline" in c.value for c in app.sidebar.caption)
    assert not any(t.key == "hf_token_input" for t in app.sidebar.text_input)
    app.sidebar.toggle(key="diarize").set_value(False).run()
    assert not any("Ready offline" in c.value for c in app.sidebar.caption)


def test_reprocessing_button_and_result(monkeypatch, tmp_path):
    from speaker_transcribe.ui import app as workspace
    from speaker_transcribe.ui.library import Recording
    from speaker_transcribe.ui.sidebar import Choices
    from speaker_transcribe.ui.source import Source

    item = Recording(Source(path=str(tmp_path / "voice.wav")))
    monkeypatch.setattr(workspace, "load_library", lambda: ({item.uid: item}, []))
    monkeypatch.setattr(Choices, "can_run", True)
    monkeypatch.setattr(workspace, "start_batch", lambda items, choices: None)
    monkeypatch.setattr(workspace, "render_transcript", lambda item: None)
    app = _run(monkeypatch)
    app.button(key="reprocess_" + item.uid).click().run()
    assert not app.exception
    assert app.button(key="running_" + item.uid).disabled
    item.segments = [TranscriptSegment(0, 1, "A", "test")]
    item.generation = "new"
    item.timeline = {"text_changed": True, "steps": [], "total": 1}
    app.run()
    assert not app.exception
    assert not app.button(key="reprocess_" + item.uid + "new").disabled
    assert any("updated transcript" in note.value for note in app.success)
    item.timeline["text_changed"] = False
    app.run()
    assert any("text is unchanged" in note.value for note in app.success)
    item.error = "worker failed"
    app.run()
    assert any("previous transcript" in note.value for note in app.warning)
    assert not app.success

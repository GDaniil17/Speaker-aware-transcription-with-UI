from types import SimpleNamespace

import pytest

from speaker_transcribe import cli, vocabulary
from speaker_transcribe.catalog import SPEECH_REPOS
from speaker_transcribe.engines import speech
from speaker_transcribe.model_downloads import model_repos
from speaker_transcribe.ui.studio import patch_text


@pytest.mark.parametrize("engine", ["whisper", "qwen3-asr", "canary", "voxtral", "gigaam"])
def test_dictionary(engine):
    settings = SimpleNamespace(
        engine=engine,
        initial_prompt="Names:",
        dictionary="Аня\nмир => свет\nМир труд => май\nсвет => день\nАня",
    )
    expected = "Names: Аня, свет, май, день" if engine in ("whisper", "qwen3-asr") else None
    assert vocabulary.prompt(settings) == expected
    row = SimpleNamespace(text="Мир труд, МИР и мирный свет.")
    vocabulary.apply([row], settings.dictionary)
    assert row.text == "май, свет и мирный день."


@pytest.mark.parametrize("bad", ["=> b", "a =>", "a => b => c", "a => b\nA => c", "x" * 32001])
def test_bad_rule(bad):
    with pytest.raises(ValueError):
        vocabulary.parse(bad)


def test_partial_line():
    text = "🎙 Я знаю имя."
    selection = (4, 9, "знаю ")
    assert patch_text(text, selection, [{"text": "помню"}]) == "🎙 Я помню имя."
    with pytest.raises(ValueError):
        patch_text(text, selection, [])
    with pytest.raises(ValueError):
        patch_text("🎙 Я помню имя.", selection, [{"text": "вижу"}])


@pytest.mark.parametrize("engine", ["canary", "voxtral"])
def test_turns(monkeypatch, engine):
    calls = []

    def request(path, **kw):
        calls.append(kw)
        return " text "

    monkeypatch.setattr(speech, "cached_model", lambda *_: SimpleNamespace(request=request))
    monkeypatch.setattr(speech, "wav_duration", lambda _: 12)
    monkeypatch.setattr(speech, "frame_energy", lambda _: None)
    monkeypatch.setattr(speech, "quiet_spans", lambda *a, **kw: [(0, 12)])
    diar = [{"start": 0, "end": 3, "speaker": 0}, {"start": 3, "end": 12, "speaker": 1}]
    settings = SimpleNamespace(engine=engine, device="cpu", language="en", translation_target=None)
    rows = list(speech.transcribe("file", settings, diar, {0: "Anna", 1: "Mike"}, None))
    assert [r.speaker for r in rows] == ["Anna", "Mike"]
    assert [c["frames"] for c in calls] == [48000, 144000]
    assert calls[1]["start"] == 3


@pytest.mark.parametrize("engine", list(SPEECH_REPOS))
def test_weights(engine):
    [(repo, files)] = model_repos(engine, "test")
    assert repo == SPEECH_REPOS[engine]
    assert "model.safetensors" in files
    assert "processor_config.json" in files


@pytest.mark.parametrize(
    "args",
    [
        ["--engine", "canary"],
        ["--engine", "canary", "--language", "fr", "--translate-to", "ru"],
        ["--engine", "voxtral", "--prompt", "test"],
    ],
)
def test_cli_validation(monkeypatch, args):
    monkeypatch.setattr(cli, "engine_available", lambda _: True)
    assert cli.main(["--input", "sample.wav", *args]) == 2


def test_turns_keep_pause_cuts_and_avoid_slivers():
    turns = [{"start": t, "speaker": i} for i, t in enumerate([0, 12, 14.9, 24])]
    windows = list(speech.turn_windows([(0, 15), (15, 30)], turns))
    assert windows == [(0, 12), (12, 15), (15, 24), (24, 30)]

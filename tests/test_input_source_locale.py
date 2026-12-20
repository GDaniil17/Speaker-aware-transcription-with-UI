"""Switching languages preserves the source without a conflicting widget default."""

from streamlit.elements.lib import policies
from streamlit.testing.v1 import AppTest


def test_source_selection_survives_language_switch(monkeypatch, caplog):
    monkeypatch.setattr(policies, "_shown_default_value_warning", False)
    app = AppTest.from_string("""
import streamlit as st
from speaker_transcribe.ui.i18n import remember_locale
from speaker_transcribe.ui.source import render_source

st.selectbox("Language", ["EN", "RU"], key="ui_language")
render_source()
remember_locale()
""").run()
    app.segmented_control[0].set_value("Local path").run()
    for language in ("RU", "EN"):
        app.selectbox(key="ui_language").set_value(language).run()
        assert not app.exception
        assert app.segmented_control[0].value == "Local path"
    assert "created with a default value" not in caplog.text

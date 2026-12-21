"""Named dictionaries kept under the local library, outside individual recordings."""

import json

import streamlit as st

from speaker_transcribe.ui.i18n import tr
from speaker_transcribe.ui.library import _write, root
from speaker_transcribe.vocabulary import PROMPT_ENGINES, parse


def render(engine):
    path = root() / "dictionaries.json"
    state = st.session_state
    if "saved_dictionaries" not in state:
        try:
            state.saved_dictionaries = (
                json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
            )
            if not isinstance(state.saved_dictionaries, dict) or not all(
                isinstance(v, str) for v in state.saved_dictionaries.values()
            ):
                raise ValueError("dictionaries.json")
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            state.pop("saved_dictionaries", None)
            return ""
    books = state.saved_dictionaries
    if "next_dictionary" in state:
        state.dictionary_choice = state.pop("next_dictionary")
    with st.expander(tr("Dictionaries")):
        selected = st.selectbox(
            tr("Active dictionary"),
            ["", *books],
            format_func=lambda n: n or tr("Off"),
            key="dictionary_choice",
        )
        st.caption(
            tr("Whisper and Qwen3-ASR use terms as context. All engines support replacements.")
        )
        if engine not in PROMPT_ENGINES:
            st.info(tr("This engine only applies replacement rules after recognition."))
        st.caption(tr("One name or term per line. Use old => new for literal replacements."))
        with st.form("dictionary_" + selected):
            name = st.text_input(tr("Dictionary name"), value=selected, max_chars=80).strip()
            text = st.text_area(
                tr("Terms and rules"),
                value=books.get(selected, ""),
                placeholder="PostgreSQL\nАнна Волкова\nпостгрес => PostgreSQL",
                max_chars=32000,
            )
            save = st.form_submit_button(tr("Save and activate"))
            if save:
                try:
                    terms, _, _ = parse(text)
                    if not name or not terms or (name in books and name != selected):
                        st.warning(tr("Enter a unique name and at least one term."))
                    else:
                        updated = {**books, name: text}
                        path.parent.mkdir(parents=True, exist_ok=True)
                        _write(path, updated)
                        state.saved_dictionaries = updated
                        state.next_dictionary = name
                        st.rerun()
                except ValueError as exc:
                    st.error(tr("Invalid or duplicate rule") + " · " + str(exc))
                except OSError as exc:
                    st.error(str(exc))
        if selected:
            st.download_button(
                tr("Export dictionary"),
                books[selected],
                file_name="dictionary.txt",
                on_click="ignore",
            )
            if st.checkbox(
                tr("Remove this dictionary"), key="remove_book_" + selected
            ) and st.button(tr("Delete"), key="delete_book"):
                updated = {k: v for k, v in books.items() if k != selected}
                _write(path, updated)
                state.saved_dictionaries = updated
                state.next_dictionary = ""
                st.rerun()
    return books.get(selected, "")

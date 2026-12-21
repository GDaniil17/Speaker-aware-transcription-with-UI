"""Transcript editor: media player plus clickable, editable transcript lines."""

from __future__ import annotations

import base64
import html
import json
from functools import cache
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from speaker_transcribe.documents import DOCUMENTS
from speaker_transcribe.transcript import TranscriptSegment
from speaker_transcribe.ui.i18n import tr
from speaker_transcribe.ui.media import audio_fallback_urls, managed_video, player_src
from speaker_transcribe.ui.waveform import waveform

ASSETS = Path(__file__).resolve().parent / "assets"

SPEAKER_PALETTE = [
    "#4363d8",
    "#3cb44b",
    "#e6194B",
    "#f58231",
    "#911eb4",
    "#42d4f4",
    "#f032e6",
    "#9A6324",
]


@cache
def _asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def _labels() -> dict[str, str]:
    """Interface text used inside the component, in the current language."""
    return {
        "options": tr("Editor tools"),
        "speed": tr("Playback speed"),
        "stop": tr("Pause after each line"),
        "everyone": tr("All speakers"),
        "starred": tr("Bookmarks only"),
        "bookmark": tr("Bookmark"),
        "note": tr("Comment"),
        "combine": tr("Merge speakers"),
        "into": tr("Keep speaker"),
        "fromSpeaker": tr("Reassign all lines from"),
        "flow": tr("Continuous text"),
        "full": tr("Full screen"),
        "leave": tr("Exit full screen"),
        "keys": tr("Keyboard shortcuts"),
        "skip": tr("Back / forward 5 s"),
        "play": tr("Play / pause"),
        "editTimes": tr("Edit timecodes"),
        "adjust": tr("Adjust line on waveform"),
        "approx": tr("Approximate word timing"),
        "exact": tr("Model word timing"),
        "noMatch": tr("No matching lines"),
        "next": tr("Previous / next line"),
        "jump": tr("Click a word to seek"),
        "noFull": tr("Full screen unavailable."),
        "download": tr("Download transcript"),
        "retryLine": tr("Reprocess selection"),
        "review": tr("Review"),
        "repeat": tr("Repeated text"),
        "overlap": tr("Overlapping lines"),
        "fast": tr("Dense speech"),
        "gap": tr("Long pause"),
        "empty": tr("Empty line"),
        "clearReview": tr("No flags"),
        "find": tr("Find in recording"),
        "replace": tr("Replace"),
        "newText": tr("Replace with"),
        "all": tr("Replace all"),
        "undo": tr("Undo"),
        "redo": tr("Redo"),
        "split": tr("Split at cursor"),
        "merge": tr("Merge with next"),
        "hint": tr("Split time is approximate."),
        "confirm": tr("Different speakers. Keep the first speaker?"),
        "speakers": tr("Speakers:"),
        "addSpeaker": tr("Add speaker"),
        "speaker": tr("Speaker"),
        "newSpeaker": tr("New speaker…"),
        "newSpeakerPrompt": tr("New speaker name for this line:"),
        "saving": tr("Saving…"),
        "saved": tr("Saved locally"),
        "storageError": tr("Cannot save edits. Download before switching files."),
        "jumpTo": tr("Jump to"),
        "fallbackPreparing": tr("Preparing audio preview…"),
        "fallbackPlaying": tr("Audio only · Video format unsupported in this browser."),
        "fallbackFailed": tr("Audio preview unavailable."),
        "retry": tr("Retry"),
    }


def player_html(
    src: str | None,
    is_video: bool,
    segments: list[TranscriptSegment],
    fallback: str | None = None,
    uid: str = "",
    filename: str = "transcript",
    draft: dict | None = None,
    peaks: list[int] | None = None,
    quick: str | None = None,
) -> str:
    """Self-contained HTML: media player + an editable, clickable transcript.

    `src` is a `data:` URI (inlined) or an `app/static/...` URL; `fallback` is an
    MP3 URL the player switches to if the browser can't decode the video.
    The bridge sends edits to the local app and acknowledges durable writes.
    """
    seg_data = [
        {
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "spk": seg.speaker,
            "text": seg.text,
            **({"words": seg.words} if seg.words else {}),
        }
        for seg in segments
    ]
    order = list(dict.fromkeys(seg.speaker for seg in segments))
    speakers = [
        {"key": spk, "name": spk, "color": SPEAKER_PALETTE[i % len(SPEAKER_PALETTE)]}
        for i, spk in enumerate(order)
    ]

    stage = ""
    if src:
        tag = "video" if is_video else "audio"
        extra = "max-height:55vh;background:#000;" if is_video else ""
        alt = f' data-fallback="{fallback}"' if fallback else ""
        if quick:
            alt += f' data-quick="{quick}"'
        media_el = (
            f'<{tag} id="player" src="{src}" controls preload="metadata" '
            f'style="width:100%;border-radius:8px;{extra}"{alt}></{tag}>'
        )
        overlay = '<div id="caption"></div>' if is_video else ""
        stage = f'<div id="stage">{media_el}{overlay}</div>'

    # "</" would end the inline <script> early if a transcript line contained it.
    def as_js(value: object) -> str:
        return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")

    file_info = {"id": uid, "name": filename, "draft": draft, "peaks": peaks}
    data_js = (
        f"const FILE = {as_js(file_info)};\n"
        f"const SEGS = {as_js(seg_data)};\n"
        f"const SPEAKERS = {as_js(speakers)};\n"
        f"const PALETTE = {as_js(SPEAKER_PALETTE)};\n"
        f"const LABELS = {as_js(_labels())};\n"
    )
    include_title = html.escape(tr("Include speaker names in the downloaded file"))
    return (
        '<!doctype html><html><head><meta charset="utf-8"><style>'
        + _asset("player.css")
        + "</style></head><body>"
        + '<div id="quickBar"><small id="draft" role="status">'
        + html.escape(tr("Saved locally"))
        + '</small><button id="quickDownload"></button>'
        + f'<select id="format" aria-label="{html.escape(tr("Export options"))}">'
        + "".join(
            f'<option value="{fmt}">{fmt.upper()}</option>'
            for fmt in ("txt", "srt", "vtt", "json", *DOCUMENTS)
        )
        + "</select></div>"
        + f'<details id="options"><summary>{html.escape(tr("Export options"))}</summary>'
        + f'<label id="filename">{html.escape(tr("Export name"))}'
        + '<input id="name" maxlength="160" /></label>'
        + '<div id="exports">'
        + f'<label title="{include_title}">'
        + f'<input type="checkbox" id="ex_spk" checked> {html.escape(tr("Speaker labels"))}</label>'
        + '<button id="ex_txt">⬇ .txt</button><button id="ex_srt">⬇ .srt</button>'
        + '<button id="ex_vtt">⬇ .vtt</button><button id="ex_json">⬇ .json</button>'
        + "</div></details>"
        + stage
        + '<div id="speakers"></div><div id="transcript"></div>'
        + "<script>"
        + data_js
        + _asset("player.js")
        + _asset("editor.js")
        + _asset("wave.js")
        + _asset("workspace.js")
        + "</script></body></html>"
    )


_editor = components.declare_component("recording_editor", path=str(ASSETS / "bridge"))


def render_transcript(item):
    # Streamlit may replay a previous component value after a dialog rerun.
    generation = item.generation
    key = "editor_" + item.uid + generation

    def save():
        if generation != item.generation or not st.session_state.get(key):
            return
        value = dict(st.session_state[key])
        if value.get("reload") or value.get("rev") == item.draft.get("rev"):
            return
        st.session_state["ack_" + item.uid] = True
        try:
            action = value.pop("action", None)
            item.edit(value)
            if action and action.get("format") in DOCUMENTS:
                fmt = action["format"]
                blob = DOCUMENTS[fmt](item.edited_segments(), value.get("include", True))
                if isinstance(blob, str):
                    blob = blob.encode()
                st.session_state["file_" + item.uid] = {
                    "name": action["name"],
                    "bytes": base64.b64encode(blob).decode(),
                }
            elif action and "line" in action:
                st.session_state["retry_line"] = (item.uid, action)
            st.session_state.pop("save_error_" + item.uid, None)
        except OSError as exc:
            st.session_state["save_error_" + item.uid] = str(exc)

    ack = st.session_state.pop("ack_" + item.uid, False)
    media = item.preview()
    # Re-register Streamlit-managed media across reruns or Streamlit retires the URL.
    src = player_src(media) if media and (not ack or managed_video(media)) else None
    video = bool(media and src and media.is_video and not src.endswith((".mp3", ".audio.mp4")))
    quick, fallback = audio_fallback_urls(media) if video and not ack else (None, None)
    if src and src.endswith(".audio.mp4"):
        _, fallback = audio_fallback_urls(media)
    if not ack and media and not src:
        st.warning(tr("Audio preview unavailable."))
    error = st.session_state.get("save_error_" + item.uid)
    if error:
        st.error(error)
    page = (
        None
        if ack
        else player_html(
            src,
            video,
            item.segments,
            fallback,
            item.uid,
            Path(item.source.name).stem,
            item.draft,
            waveform(Path(media.payload)) if src and media.kind == "path" else None,
            quick,
        )
    )
    _editor(
        key=key,
        on_change=save,
        document=st.session_state.pop("file_" + item.uid, None),
        identity=item.uid
        + item.generation
        + tr("Speaker")
        + str((item.timeline or {}).get("completed_at", (item.timeline or {}).get("total", ""))),
        page=page,
        rev=item.draft.get("rev"),
        failed=bool(error),
        height=1150 if video else 870,
    )

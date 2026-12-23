"""On-demand comparisons and transcript revisions. No model probes during editing."""

import difflib
import hashlib
import html
import json
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

import streamlit as st

from speaker_transcribe.audio import prepare_audio
from speaker_transcribe.catalog import (
    ENGINES,
    VOXTRAL_LANGUAGES,
    gigaam_languages,
    is_english_only_model,
)
from speaker_transcribe.config import Settings
from speaker_transcribe.model_downloads import model_is_cached
from speaker_transcribe.pipeline import run_pipeline
from speaker_transcribe.runtime import detect_backend, engine_available
from speaker_transcribe.ui.formatting import format_duration, format_size, format_step_duration
from speaker_transcribe.ui.i18n import tr
from speaker_transcribe.ui.library import _write
from speaker_transcribe.ui.revision_diff import render_diff
from speaker_transcribe.ui.run import _pool, show_token_needed


def local_models(choices):
    backend = choices.options.get("backend", "auto")
    if backend == "auto":
        backend = detect_backend()
    language = choices.options.get("language")
    models = {}
    seen = set()
    for engine, spec in ENGINES.items():
        if (engine == "canary" and not language) or not engine_available(engine):
            continue
        for model in spec.models:
            languages = gigaam_languages(model) if engine == "gigaam" else spec.languages
            if engine == "voxtral":
                languages = VOXTRAL_LANGUAGES
            if language and languages and language not in languages:
                continue
            if (
                engine == "whisper"
                and is_english_only_model(model)
                and language not in (None, "en")
            ):
                continue
            canonical = "large-v3-turbo" if model == "turbo" else model
            if (engine, canonical) in seen or not model_is_cached(engine, model, backend):
                continue
            seen.add((engine, canonical))
            models[model] = engine
    return models


def options_for(choices, engine, model):
    options = dict(choices.options)
    if engine != choices.engine:
        # Keep common options, not engine-specific decoding or accelerator overrides.
        common = {
            "language",
            "silence_filter",
            "diarize",
            "min_speakers",
            "max_speakers",
            "channels",
            "diarization_device",
            "diarization_model",
            "dictionary",
            "stall_timeout",
            "chunk_fallback",
        }
        options = {k: v for k, v in options.items() if k in common}
    if ENGINES[engine].languages is None:
        options["language"] = None
    options.pop("translation_target", None)
    options.update(engine=engine, whisper_model=model)
    return options


@contextmanager
def memory_sample():
    """Optional peak RSS of Studio and its workers, only during a comparison."""
    stats = {}
    try:
        import psutil
    except ImportError:
        yield stats
        return

    done = Event()

    def sample():
        try:
            process = psutil.Process()
            while True:
                rss = process.memory_info().rss
                for child in process.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except (psutil.Error, OSError):
                        continue
                stats["peak_rss"] = max(stats.get("peak_rss", 0), rss)
                if done.wait(0.2):
                    break
        except (psutil.Error, OSError):
            return

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield stats
    finally:
        done.set()
        thread.join(timeout=0.25)


def recognize(item, options, start, end):
    settings = Settings(
        input_path=item.source.path,
        **{**options, "start": start, "duration": end - start, "diarize": False, "channels": "mix"},
    )
    pool = _pool()
    pool.trim(1)
    then = time.perf_counter()
    with memory_sample() as stats, pool.activate():
        rows = run_pipeline(settings)
    return {**stats, "seconds": time.perf_counter() - then, "rows": [asdict(row) for row in rows]}


def clipped_rows(item, first, last, result):
    """Replace only the selected lines. Preserve internal speaker IDs, including edits."""
    rows = []
    for i, seg in enumerate(item.current_rows()):
        row = {"start": seg.start, "end": seg.end, "spk": seg.speaker, "text": seg.text}
        row.update(item.draft.get("changes", {}).get(str(i), {}))
        if "rows" in item.draft:
            row = {**item.draft["rows"][i], **row}
        elif seg.words and row["text"] == seg.text:
            row["words"] = seg.words
        rows.append(row)
    old = rows[first : last + 1]
    start, end = old[0]["start"], max(r["end"] for r in old)
    new = []
    for seg in result:
        a, b = max(start, seg["start"]), min(end, seg["end"])
        if b <= a or not seg["text"].strip():
            continue
        closest = max(old, key=lambda r: min(r["end"], b) - max(r["start"], a))
        row = {"start": a, "end": b, "spk": closest["spk"], "text": seg["text"]}
        if seg.get("words"):
            row["words"] = seg["words"]
        new.append(row)
    if not new:
        raise ValueError(tr("No speech detected in the selected fragment."))
    notes = [r["note"] for r in old if r.get("note")]
    if notes:
        new[0]["note"] = "\n".join(notes)
    if any(r.get("star") for r in old):
        new[0]["star"] = True
    return rows[:first] + new + rows[last + 1 :]


def word_bounds(segment, left, right):
    """Match the selected span in order, even when a word occurs twice."""
    cursor = 0
    hits = []
    for start, end, raw in segment.words or ():
        word = raw.strip()
        if not word:
            continue
        at = segment.text.find(word, cursor)
        if at < 0:
            return None
        cursor = at + len(word)
        if at < right and cursor > left:
            hits.append((start, end))
    if hits:
        a, b = max(segment.start, hits[0][0]), min(segment.end, hits[-1][1])
        if a < b:
            return a, b
    return None


def patch_text(text, selection, result):
    left, right, expected = selection
    if not 0 <= left < right <= len(text) or text[left:right] != expected:
        raise ValueError(tr("Selection changed. Select the text again."))
    replacement = " ".join(r["text"].strip() for r in result if r["text"].strip())
    if not replacement:
        raise ValueError(tr("No speech detected in the selected fragment."))
    # Preserve whitespace often included by double-click or drag selection.
    return (
        text[: left + len(expected) - len(expected.lstrip())]
        + replacement
        + text[right - (len(expected) - len(expected.rstrip())) :]
    )


def apply_clip(item, first, last, result, model, selection=None):
    if selection:
        seg = item.edited_segments()[first]
        changed = patch_text(seg.text, selection, result)
        result = [{"start": seg.start, "end": seg.end, "text": changed}]
    rows = clipped_rows(item, first, last, result)
    draft = dict(item.draft, rows=rows, changes={}, rev=uuid4().hex)
    settings = dict(item.settings, last_patch={"model": model, "first": first, "last": last})
    item.publish(replace(item, draft=draft, settings=settings))


def refresh(item):
    for prefix in ("ack_", "save_error_"):
        st.session_state.pop(prefix + item.uid, None)
    st.rerun()


def word_error_rate(reference, hypothesis):
    """Word-level edit distance, ignoring case and punctuation."""
    expected, actual = (re.findall(r"\w+", t.casefold()) for t in (reference, hypothesis))
    if not expected or len(expected) * len(actual) > 2_000_000:
        return None
    costs = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        row = [i]
        for j, token in enumerate(actual, 1):
            row.append(min(row[-1] + 1, costs[j] + 1, costs[j - 1] + (word != token)))
        costs = row
    return costs[-1] / len(expected)


def compare_text(original, current):
    # Bound work for long versions and highly repetitive transcripts.
    a, b = original.split(), current.split()
    offset = 0
    while offset < min(len(a), len(b)) and a[offset] == b[offset]:
        offset += 1
    if offset == len(a) == len(b):
        st.caption(tr("Same text"))
        return
    start = max(0, offset - 12)
    a, b = a[start : start + 600], b[start : start + 600]
    pieces = []
    for tag, i, j, k, end in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if tag in ("delete", "replace"):
            pieces.append("<del>" + html.escape(" ".join(a[i:j])) + "</del>")
        if tag in ("insert", "replace"):
            pieces.append("<mark>" + html.escape(" ".join(b[k:end])) + "</mark>")
        if tag == "equal":
            pieces.append(html.escape(" ".join(a[i:j])))
    st.html('<div style="overflow-wrap:anywhere">' + " ".join(pieces) + "</div>")


def versions(item, latest=False):
    if (
        not latest
        and item.segments
        and st.button(tr("Save version"), icon=":material/bookmark_add:")
    ):
        item.checkpoint()
        st.success(tr("Saved locally"))
    paths = item.versions()
    if not paths:
        st.caption(tr("No saved versions yet."))
        return

    def label(path):
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m.%Y %H:%M:%S.%f")[:-3]

    if latest:
        name = (item.timeline or {}).get("previous_version")
        path = next((p for p in paths if p.name == name), None) if name else paths[0]
        if not path:
            st.warning(tr("No saved versions yet."))
            return
        st.caption(label(path))
    else:
        path = st.selectbox(tr("Saved versions"), paths, format_func=label)
    previous = item.previous(path)
    rows = previous.edited_segments()
    st.caption(f"{previous.model} · {len(rows)} {tr('Lines')} · {previous.detector}")
    with st.expander(tr("Settings")):
        st.json(previous.settings, expanded=False)
    with st.expander(tr("Saved transcript")), st.container(height=235):
        st.text("\n".join(f"{r.speaker}: {r.text}" for r in rows))
    key = item.uid + item.generation + path.stem
    render_diff(rows, item.edited_segments(), key)
    if st.button(tr("Restore version"), type="primary", key="restore_" + key):
        if previous.timeline:
            previous.timeline.pop("text_changed", None)
        item.publish(previous)
        st.session_state.restored_version = item.uid
        refresh(item)


def compare(item, choices, request=None):
    rows = item.edited_segments()
    line = request["line"] if request else None
    selection = request.get("selection") if request else None
    key = f"{item.uid}_{item.generation}_{line}_{selection[:2] if selection else ''}"
    st.caption(tr("Choose lines up to 3 minutes. Models run one at a time without diarization."))
    path = item.folder / "comparison.json"
    previous = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    saved = previous.get("range", [])
    reuse = line is None and saved and saved[0] == item.generation
    initial = saved[1] if reuse else line or 0
    left, right = st.columns(2)
    first = (
        left.number_input(
            tr("First line"), 1, len(rows), min(len(rows), initial + 1), key="a" + key
        )
        - 1
    )
    default = first
    if reuse and first == initial:
        default = min(len(rows) - 1, saved[2])
    elif line is None:
        while default + 1 < len(rows) and rows[default + 1].end - rows[first].start <= 60:
            default += 1
    last = (
        right.number_input(
            tr("Last line"), first + 1, len(rows), default + 1, key=f"b{key}_{first}"
        )
        - 1
    )
    selected = rows[first : last + 1]
    start, end = selected[0].start, max(r.end for r in selected)
    if selection and first == last == line:
        left_pos, right_pos, expected = selection
        text = selected[0].text
        if not 0 <= left_pos < right_pos <= len(text) or text[left_pos:right_pos] != expected:
            st.warning(tr("Selection changed. Select the text again."))
            return
        times = word_bounds(selected[0], left_pos, right_pos)
        if times:
            st.caption(tr("Model word timing"))
        else:
            st.caption(
                tr("Estimated from the text. Listen and adjust the audio boundaries in seconds.")
            )
            scale = (end - start) / len(text)
            times = (start + left_pos * scale, start + right_pos * scale)
        a, b = st.columns(2)
        low, high = float(start), float(end)
        start = a.number_input(
            tr("Start (s)"),
            low,
            high,
            float(times[0]),
            step=0.1,
            format="%.2f",
            key="start_" + key,
        )
        end = b.number_input(
            tr("End (s)"),
            low,
            high,
            min(high, float(times[1])),
            step=0.1,
            format="%.2f",
            key="end_" + key,
        )
    else:
        selection = None
    duration = end - start
    if not 0 < duration <= 180:
        st.warning(tr("Choose a shorter range or split the line in the editor."))
        return
    original = selection[2] if selection else " ".join(r.text for r in selected)
    st.caption(f"{format_duration(start)} – {format_duration(end)} · {item.model}")
    with st.container(height=105):
        st.text(original)
    if st.button(tr("Listen to selection"), icon=":material/play_arrow:"):
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "preview.wav"
            prepare_audio(item.source.path, wav, start=start, duration=duration)
            st.audio(wav.read_bytes(), format="audio/wav", autoplay=True)
    models = local_models(choices)
    current = choices.options.get("whisper_model")
    if current in models:
        models = {current: models[current], **models}
    if not models:
        st.info(tr("Download a compatible model in Settings."))
        return
    defaults = [m for m in previous.get("results", {}) if reuse and m in models]
    suggested = [m for m, e in models.items() if e != "voxtral" or m == current]
    picks = st.multiselect(
        tr("Downloaded models"),
        list(models),
        default=defaults or suggested[: 1 if line is not None else 2],
        max_selections=3,
        key="models" + key,
    )
    signature = [
        item.generation,
        first,
        last,
        start,
        end,
        hashlib.sha256(original.encode()).hexdigest(),
        selection[:2] if selection else None,
    ]
    st.caption(tr("Time includes model loading. Repeating a run may be faster."))
    if st.button(tr("Run selection"), type="primary", disabled=not picks):
        data = {"range": signature, "results": {}}
        _write(path, data)
        for model in picks:
            options = options_for(choices, models[model], model)
            try:
                with st.spinner(model):
                    result = recognize(item, options, start, end)
                result["engine"] = models[model]
                data["results"][model] = result
                _write(path, data)
            except Exception as exc:
                st.error(f"{model} · {exc}")
    else:
        data = previous
    if data.get("range") != signature or not data["results"]:
        return
    with st.expander(tr("Reference transcript for WER")):
        reference = st.text_area(
            tr("Correct text for this selection"), max_chars=8000, key=f"ref_{key}_{first}_{last}"
        )
        st.caption(tr("WER ignores case and punctuation. Use for languages with word spaces."))
    baseline = None
    for model, result in data["results"].items():
        if model not in models or model not in picks:
            continue
        elapsed = result["seconds"]
        st.markdown(
            f"**{model}** · {format_step_duration(elapsed)} · {duration / max(elapsed, 0.001):.1f}×"
        )
        if result.get("peak_rss"):
            st.caption(tr("Peak RAM, Studio and workers") + " · " + format_size(result["peak_rss"]))
        if not result["rows"]:
            st.caption(tr("No speech detected in the selected fragment."))
            continue
        text = " ".join(r["text"] for r in result["rows"])
        st.text(text)
        if selection:
            with st.expander(tr("Preview edited line"), expanded=True):
                st.text(patch_text(selected[0].text, selection, result["rows"]))
        if reference.strip():
            score = word_error_rate(reference, text)
            st.caption("WER · " + (f"{score:.1%}" if score is not None else "—"))
        if baseline:
            with st.expander(tr("Compare with") + " " + baseline[0]):
                compare_text(baseline[1], text)
        else:
            baseline = model, text
        with st.expander(tr("First differences from current text")):
            compare_text(original, text)
        confirmed = True
        if len({r.speaker for r in selected}) > 1:
            st.caption(tr("Speakers will be assigned by time overlap. Check the result."))
            preview = clipped_rows(item, first, last, result["rows"])
            preview = preview[first : len(preview) - (len(rows) - last - 1)]
            with st.expander(tr("Preview speaker changes")):
                names = {s["key"]: s["name"] for s in item.draft.get("speakers", [])}
                for r in preview:
                    st.text(f"{names.get(r['spk'], r['spk'])}: {r['text']}")
            confirmed = st.checkbox(
                tr("I checked the speaker assignments"),
                key=f"speakers_{key}_{first}_{last}_{model}_{elapsed}",
            )
        with st.container(horizontal=True):
            if st.button(tr("Replace selection"), key="apply" + model, disabled=not confirmed):
                apply_clip(item, first, last, result["rows"], model, selection)
                refresh(item)
            if st.button(
                tr("Run on whole recording"),
                key="whole" + model,
                disabled=bool(choices.ladder_error),
            ):
                if choices.needs_token:
                    show_token_needed()
                options = options_for(choices, models[model], model)
                options.update(start=0.0, duration=None)
                st.session_state["whole_run"] = (
                    item.uid,
                    replace(choices, engine=models[model], options=options),
                )
                st.rerun()


def open_tools(item, choices, mode, request=None):
    @st.dialog(tr(mode), width="large")
    def dialog():
        st.caption(tr("The current transcript is saved as a version before replacement."))
        try:
            if mode in ("Versions", "Compare with previous version"):
                versions(item, latest=mode != "Versions")
            else:
                compare(item, choices, request)
        except (OSError, ValueError, KeyError) as exc:
            st.error(str(exc))

    dialog()

"""Line alignment and safe, side-by-side transcript comparisons."""

import difflib
import html
import re
from collections import Counter

import streamlit as st

from speaker_transcribe.ui.i18n import tr


def changes(before, after):
    """Anchor unchanged lines by text, then align rewritten gaps by time."""
    matcher = difflib.SequenceMatcher(None, [r.text for r in before], [r.text for r in after])
    for tag, i, end, j, stop in matcher.get_opcodes():
        while i < end or j < stop:
            left = before[i] if i < end else None
            right = after[j] if j < stop else None
            if tag != "equal" and left and right:
                if left.end <= right.start and left.start < right.start:
                    right = None
                elif right.end <= left.start and right.start < left.start:
                    left = None
            if left is None:
                kind = "Added"
            elif right is None:
                kind = "Removed"
            elif left.text != right.text or left.speaker != right.speaker:
                kind = "Changed"
            elif (left.start, left.end) != (right.start, right.end):
                kind = "Timing only"
            else:
                kind = None
            if kind:
                yield kind, left, right
            i += int(left is not None)
            j += int(right is not None)


def highlight(old, new):
    a, b = (re.findall(r"\w+|\s+|[^\w\s]", s) for s in (old, new))
    left, right = [], []
    for tag, i, end, j, stop in difflib.SequenceMatcher(None, a, b).get_opcodes():
        x, y = html.escape("".join(a[i:end])), html.escape("".join(b[j:stop]))
        left.append(
            x if tag == "equal" or not x else f'<del style="background:#ef444438">{x}</del>'
        )
        right.append(
            y if tag == "equal" or not y else f'<ins style="background:#22c55e38">{y}</ins>'
        )
    return "".join(left), "".join(right)


def clock(seconds):
    minutes, ms = divmod(round(seconds * 1000), 60000)
    return f"{minutes:02}:{ms // 1000:02}.{ms % 1000:03}"


def render_diff(before, after, key):
    rows = list(changes(before, after))
    if not rows:
        st.info(tr("No differences in text, speakers or timing."))
        return
    counts = Counter(kind for kind, _, _ in rows)
    st.caption(" · ".join(f"{tr(kind)} {count}" for kind, count in counts.items()))
    if (
        counts["Timing only"]
        and len(counts) > 1
        and not st.checkbox(tr("Include timing-only changes"), key="times_" + key)
    ):
        rows = [r for r in rows if r[0] != "Timing only"]
        key += "_content"
    start = 0
    if len(rows) > 20:
        start = st.selectbox(
            tr("Changes"),
            range(0, len(rows), 20),
            format_func=lambda n: f"{n + 1}–{min(n + 20, len(rows))} / {len(rows)}",
            key="page_" + key,
        )
    with st.container(height=380):
        for kind, old, new in rows[start : start + 20]:
            st.caption(tr(kind))
            texts = highlight(old.text if old else "", new.text if new else "")
            for col, row, text, label in zip(
                st.columns(2), (old, new), texts, ("Before", "Now"), strict=True
            ):
                if row:
                    col.text(f"{tr(label)} · {clock(row.start)}–{clock(row.end)} · {row.speaker}")
                    col.html(
                        f'<div style="white-space:pre-wrap;overflow-wrap:anywhere">{text}</div>'
                    )
                else:
                    col.text("—")
            st.divider()

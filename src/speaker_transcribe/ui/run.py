"""Running the pipeline from the UI with a live step list and progress bar."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import streamlit as st

from speaker_transcribe.catalog import DIARIZATION_MODEL
from speaker_transcribe.config import Settings
from speaker_transcribe.file_queue import budget, max_file_workers, parallelism
from speaker_transcribe.pipeline import run_pipeline
from speaker_transcribe.ui.formatting import (
    format_duration,
    format_step_duration,
    format_total_duration,
)
from speaker_transcribe.ui.i18n import progress_text, tr
from speaker_transcribe.ui.library import Recording
from speaker_transcribe.worker import WorkerPool


class _LiveStatus:
    """Collects pipeline callbacks from a worker thread and repaints the UI.

    The pipeline blocks for minutes between its per-chunk callbacks, so it runs
    in a worker thread while the main thread repaints on a timer. That keeps the
    elapsed clock ticking instead of only updating when the percentage changes.
    """

    def __init__(self) -> None:
        self.started = 0.0
        # Written by the worker thread, read by the main thread.
        self._lock = threading.Lock()
        self._logs: list[tuple[str, float]] = []
        self._stage: str | None = None
        self._frac = 0.0
        self._eta: float | None = None
        self._oneshot: str | None = None

    def timeline(self):
        end = time.monotonic()
        steps = []
        for index, (msg, start) in enumerate(self._logs):
            if not msg.startswith("Done —"):
                stop = self._logs[index + 1][1] if index + 1 < len(self._logs) else end
                steps.append((msg, stop - start))
        return {"total": end - self.started, "steps": steps}

    def attach(self, status, bar_slot):
        self.status = status
        self.bar_slot = bar_slot
        self.bar = bar_slot.progress(0.0, text=tr("Preparing…"))
        # Main-thread state.
        self._written = 0
        self._oneshot_shown = False
        self._stage_key: str | None = None
        self._stage_started = 0.0
        self._step_slot = None
        self._step_text = ""
        self._step_started = 0.0

    # --- worker thread ---------------------------------------------------------

    def log(self, msg: str) -> None:
        with self._lock:
            self._logs.append((msg, time.monotonic()))

    def progress(self, stage: str, frac: float, eta: float | None) -> None:
        with self._lock:
            if "no live progress" in stage:
                self._oneshot = stage
                return
            self._oneshot = None
            self._stage = stage
            self._frac = min(max(float(frac), 0.0), 1.0)
            self._eta = eta

    # --- main thread -----------------------------------------------------------

    def finish_step(self, at: float) -> None:
        if self._step_slot is None:
            return
        took = at - self._step_started
        self._step_slot.markdown(f"✓ {self._step_text} · **{format_step_duration(took)}**")
        self._step_slot = None

    def refresh(self) -> None:
        with self._lock:
            stage, frac, eta, oneshot = self._stage, self._frac, self._eta, self._oneshot
            new_logs = self._logs[self._written :]
            self._written = len(self._logs)

        for msg, at in new_logs:
            self.finish_step(at)
            if msg.startswith("Done —"):
                continue
            self._step_text = progress_text(msg)
            self._step_started = at
            self._step_slot = self.status.empty()
        if self._step_slot is not None:
            running = format_step_duration(time.monotonic() - self._step_started)
            self._step_slot.markdown(f"⏳ {self._step_text} · {running}")

        if oneshot is not None:
            if not self._oneshot_shown:
                self.bar_slot.empty()
                self.bar = None
                self.status.caption(tr("This step reports time but no live percentage."))
                self._oneshot_shown = True
            return
        if stage is None:
            return

        now = time.monotonic()
        # Start the clock when a new stage begins; keep it running across the
        # whole stage (frac sits at 0 for the entire first chunk). Key on the
        # text before any " (…)" suffix so a live byte readout that changes
        # every tick (e.g. "Downloading model (1.4 GB / 2.4 GB)") doesn't keep
        # resetting the elapsed clock.
        stage_key = stage.split(" (", 1)[0]
        if self._stage_key != stage_key:
            self._stage_key, self._stage_started = stage_key, now
        elapsed = now - self._stage_started
        if eta is not None:
            remaining: float | None = float(eta)
        elif frac > 0.02:
            remaining = elapsed * (1.0 - frac) / frac
        else:
            remaining = None
        label = (
            f"{progress_text(stage)}… {int(frac * 100)}% · "
            f"{format_duration(elapsed)} {tr('elapsed')}"
        )
        if remaining is not None:
            label += f" / ~{format_duration(remaining)} {tr('left')}"
        if self.bar is None:
            # A one-shot stage (e.g. the whole-file attempt on MLX) took the bar
            # away; chunked retries do report progress, so bring it back.
            self.bar = self.bar_slot.progress(0.0, text=label)
            self._oneshot_shown = False
        self.bar.progress(frac, text=label)


def show_token_needed() -> None:
    st.error(
        f"🔑 {tr('A Hugging Face token is needed once to download the speaker model.')}\n\n"
        f"[Token](https://huggingface.co/settings/tokens) · "
        f"[Model terms](https://huggingface.co/{DIARIZATION_MODEL})\n\n"
        f"{tr('Paste the token in Settings, or turn off speaker identification.')}"
    )


def show_last_run(timeline: dict | None) -> None:
    """The step timings of the previous run, collapsed."""
    if not timeline:
        return
    with st.status(
        f"{tr('Last run')} · {format_duration(timeline['total'])}",
        state="complete",
        expanded=False,
    ):
        for message, seconds in timeline["steps"]:
            st.markdown(f"✓ {progress_text(message)} · **{format_step_duration(seconds)}**")
        st.markdown(f"**{tr('Total time')} · {format_total_duration(timeline['total'])}**")


@st.cache_resource
def _pool():
    return WorkerPool(max_file_workers())


def _execute(pool: WorkerPool, item: Recording, settings: Settings, live: _LiveStatus):
    """No Streamlit calls here. Persist results even if the page reruns."""
    live.started = time.monotonic()
    candidate = replace(
        item, error="", model=settings.whisper_model, detector=settings.silence_filter, draft={}
    )
    try:
        with pool.activate():
            candidate.segments = run_pipeline(
                settings, progress=live.log, on_progress=live.progress
            )
        candidate.timeline = live.timeline()
        candidate.timeline["completed_at"] = time.time()
        candidate.save()
        candidate.edit({})
    except Exception as exc:
        # Keep the last successful transcript and edits after a failed rerun.
        item.error = str(exc) or type(exc).__name__
        try:
            item.save()
            item.edit(item.draft)
        except OSError:
            pass
        return
    item.segments = candidate.segments
    item.model = candidate.model
    item.detector = candidate.detector
    item.timeline = candidate.timeline
    item.error = ""
    item.draft = {}
    item.__dict__.pop("_summary", None)


def is_processing(uid):
    batch = st.session_state.get("pending_batch")
    return bool(
        batch and any(item.uid == uid and not future.done() for item, _, future in batch[2])
    )


def start_batch(items, choices):
    """Stage inputs once, then let the next available worker take the longest file."""
    if any(is_processing(item.uid) for item in items):
        return
    ready = []
    for item in items:
        try:
            if not (item.folder / "result.json").exists():
                item.error = tr("Processing interrupted")
                item.save()
            ready.append(item)
        except (OSError, ValueError) as exc:
            item.error = f"{tr('Could not save recording')} · {exc}"
        st.session_state.recordings[item.uid] = item
    if not ready:
        st.session_state.active = items[0].uid
        st.rerun()
    settings = choices.settings_for(ready[0].source.path)
    width = parallelism(settings, len(ready), choices.file_workers)
    settings = budget(settings, width)
    pool = _pool()
    pool.trim(width)
    executor = ThreadPoolExecutor(max_workers=width, thread_name_prefix="recording")
    jobs = []
    try:
        for item in sorted(ready, key=lambda r: -r.duration):
            live = _LiveStatus()
            future = executor.submit(
                _execute, pool, item, replace(settings, input_path=item.source.path), live
            )
            jobs.append((item, live, future))
    finally:
        executor.shutdown(wait=False)
    for item in ready:
        st.session_state.pop("editor_" + item.uid, None)
        st.session_state.pop("ack_" + item.uid, None)
        st.session_state.pop("save_error_" + item.uid, None)
    st.session_state.pending_batch = (items, width, jobs)
    watch_batch()


def watch_batch():
    items, width, jobs = st.session_state.pending_batch
    overall = st.empty()
    attached = set()
    pending = list(jobs)
    while pending:
        for job in pending.copy():
            item, live, future = job
            if not future.running() and not future.done():
                continue
            if item.uid not in attached:
                st.text(item.source.name)
                st.button(tr("Processing this recording…"), disabled=True, key="busy_" + item.uid)
                live.attach(st.status(tr("Working…"), expanded=width == 1), st.empty())
                attached.add(item.uid)
            live.refresh()
            if future.done():
                try:
                    future.result()
                except Exception as exc:
                    item.error = str(exc) or type(exc).__name__
                live.finish_step(time.monotonic())
                live.bar_slot.empty()
                live.status.update(
                    label=tr("Failed") if item.error else tr("Done"),
                    state="error" if item.error else "complete",
                    expanded=False,
                )
                pending.remove(job)
        done = len(items) - len(pending)
        overall.progress(
            done / len(items),
            text=f"{tr('Processed')} · {done}/{len(items)}    {tr('Concurrent files')} · {width}",
        )
        if pending:
            time.sleep(0.3)
    del st.session_state.pending_batch
    st.session_state.batch_notice = [
        (r.title or r.source.name, r.error, len(r.segments or [])) for r in items
    ]
    st.session_state.active = next((r.uid for r in items if r.segments), items[0].uid)
    st.rerun()

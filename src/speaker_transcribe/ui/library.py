"""Private, local single-user recording library and archive export."""

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from speaker_transcribe.documents import DOCUMENTS
from speaker_transcribe.export import EXPORTERS
from speaker_transcribe.transcript import TranscriptSegment
from speaker_transcribe.ui import media
from speaker_transcribe.ui.source import Source


def root() -> Path:
    return Path(os.getenv("SPEAKER_LIBRARY", "~/.speaker-transcribe/recordings")).expanduser()


def _write(path: Path, data: dict | list[str]):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


@dataclass
class Recording:
    source: Source
    uid: str = field(default_factory=lambda: uuid4().hex)
    segments: list[TranscriptSegment] | None = None
    timeline: dict | None = None
    error: str = ""
    model: str = ""
    detector: str = "off"
    title: str = ""
    duration: float = 0
    created: float = field(default_factory=time.time)
    draft: dict = field(default_factory=dict)

    settings: dict = field(default_factory=dict)
    generation: str = ""

    @property
    def folder(self):
        return root() / self.uid

    def preview(self) -> media.Media | None:
        upload = self.source.uploaded
        if upload is not None:
            return media.Media("bytes", upload.getvalue(), upload.name, upload.size)
        path = Path(self.source.path)
        try:
            return media.Media("path", str(path), path.name, path.stat().st_size)
        except OSError:
            return None

    def snapshot(self):
        """Return transcript data only. Media and the recording title stay shared."""
        return {
            "model": self.model,
            "detector": self.detector,
            "timeline": self.timeline,
            "settings": self.settings,
            "segments": None if self.segments is None else [vars(s) for s in self.segments],
            "draft": self.draft,
        }

    @property
    def edits_path(self):
        return self.folder / (f"edits-{self.generation}.json" if self.generation else "edits.json")

    def checkpoint(self):
        if not self.segments:
            return
        versions = self.folder / "versions"
        versions.mkdir(mode=0o700, exist_ok=True)
        path = versions / f"{time.time_ns()}.json"
        _write(path, self.snapshot())
        return path

    def versions(self):
        return sorted((self.folder / "versions").glob("[0-9]*.json"), reverse=True)

    def previous(self, path):
        if path not in self.versions() or path.is_symlink():
            raise ValueError("Invalid version")
        data = json.loads(path.read_text(encoding="utf8"))
        data["segments"] = [TranscriptSegment(**s) for s in data["segments"]]
        return replace(self, error="", **data)

    def publish(self, candidate):
        """Publish the new generation atomically after archiving the previous one."""
        checkpoint = self.checkpoint()
        if checkpoint and candidate.timeline is not None:
            candidate.timeline = dict(candidate.timeline, previous_version=checkpoint.name)
        previous = self.edits_path
        candidate.generation = uuid4().hex
        candidate.save()
        self.__dict__.update(vars(candidate))
        self.__dict__.pop("_summary", None)
        # A stale edits file cannot override a newer generation, even after a crash.
        with contextlib.suppress(OSError):
            previous.unlink(missing_ok=True)

    def save(self):
        self.__dict__.pop("_summary", None)
        name = Path(self.source.name).name
        if name in ("", ".", "..") or Path(name).suffix.lower() not in media.MEDIA_EXTS:
            raise ValueError("Invalid media filename")
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = self.folder / name
        if self.source.path != str(target):
            if self.source.uploaded is not None:
                target.write_bytes(self.source.uploaded.getbuffer())
            else:
                shutil.copyfile(self.source.path, target)
            self.source = Source(path=str(target))
            self.duration = media_duration(target)
        _write(
            self.folder / "result.json",
            {
                "name": name,
                "duration": self.duration,
                "created": self.created,
                "title": self.title,
                "generation": self.generation,
                "error": self.error,
                **self.snapshot(),
            },
        )

    def delete(self) -> None:
        """Remove the managed copy and derived data, never the imported source."""
        from speaker_transcribe.ui.waveform import discard_waveform

        if not re.fullmatch("[a-f0-9]{32}", self.uid) or self.folder.is_symlink():
            raise ValueError("Invalid recording directory")
        if not self.folder.exists():
            return
        preview = self.preview()
        if preview and preview.kind == "path" and Path(preview.payload).parent == self.folder:
            discard_waveform(Path(preview.payload))
            media.discard_previews(preview)
        shutil.rmtree(self.folder)

    def edit(self, draft):
        _write(self.edits_path, draft)
        self.draft = draft
        self.__dict__.pop("_summary", None)

    @property
    def media_size(self):
        preview = self.preview()
        return preview.size if preview else 0

    def summary(self):
        if not hasattr(self, "_summary"):
            rows = self.edited_segments()
            self._summary = (len({r.speaker for r in rows}), len(rows))
        return self._summary

    def current_rows(self):
        if "rows" in self.draft:
            return [
                TranscriptSegment(r["start"], r["end"], r["spk"], r["text"], r.get("words"))
                for r in self.draft["rows"]
            ]
        return self.segments or []

    def edited_segments(self):
        names = {s["key"]: s["name"] for s in self.draft.get("speakers", [])}
        rows = []
        for i, seg in enumerate(self.current_rows()):
            change = self.draft.get("changes", {}).get(str(i), {})
            speaker = change.get("spk", seg.speaker)
            text = change.get("text", seg.text)
            rows.append(
                replace(
                    seg,
                    speaker=names.get(speaker, speaker),
                    text=text,
                    words=seg.words if text == seg.text else None,
                )
            )
        return rows


def media_duration(path):
    from speaker_transcribe.audio import get_ffmpeg

    try:
        info = subprocess.run(
            [get_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path)],
            capture_output=True,
            timeout=8,
        ).stderr
        match = re.search(rb"Duration: (\d+):(\d+):([\d.]+)", info)
        if match:
            h, m, s = map(float, match.groups())
            return 3600 * h + 60 * m + s
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        pass
    return 0


def load_library():
    items = {}
    errors = []
    for path in sorted(root().glob("*/result.json"), key=lambda p: p.stat().st_mtime_ns):
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            name = data.pop("name")
            if (
                Path(name).name != name
                or path.parent.is_symlink()
                or not re.fullmatch("[a-f0-9]{32}", path.parent.name)
            ):
                raise ValueError("Invalid library path")
            if data["segments"] is not None:
                data["segments"] = [TranscriptSegment(**s) for s in data["segments"]]
            data.setdefault("created", path.stat().st_mtime)
            item = Recording(Source(path=str(path.parent / name)), uid=path.parent.name, **data)
            if item.generation and not re.fullmatch("[a-f0-9]{32}", item.generation):
                raise ValueError("Invalid generation")
            draft = item.edits_path
            if draft.exists():
                item.draft = json.loads(draft.read_text(encoding="utf8"))
            items[item.uid] = item
        except (ValueError, TypeError, KeyError, OSError) as exc:
            errors.append(f"{path.parent.name}: {exc}")
    return items, errors


def search_library(library, query):
    """Match original and export names or current text. Return a short excerpt per hit."""
    needle = " ".join(query.casefold().split())
    hits = {}
    for uid, item in library.items():
        if not needle or any(
            needle in " ".join(name.casefold().split())
            for name in (item.title, item.source.name, item.draft.get("name", ""))
        ):
            hits[uid] = ""
            continue
        changes = item.draft.get("changes", {})
        for i, segment in enumerate(item.current_rows()):
            line = " ".join(changes.get(str(i), {}).get("text", segment.text).split())
            pos = line.casefold().find(needle)
            if pos >= 0:
                start, end = max(0, pos - 24), pos + len(needle) + 40
                hits[uid] = (
                    ("…" if start else "") + line[start:end] + ("…" if end < len(line) else "")
                )
                break
    return hits


def archive(items, selection: dict[str, list[str]] | None = None):
    output = BytesIO()
    used = set()
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        for item in items:
            formats = EXPORTERS if selection is None else selection.get(item.uid, [])
            if not item.segments or not formats:
                continue
            original = Path(item.source.name).stem
            name = item.draft.get("name", "").strip()
            if name != original:
                name = re.sub(r"\.(txt|srt|vtt|json|docx|md)$", "", name, flags=re.I)
            base = (
                re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name or original).strip(" .") or "transcript"
            )
            stem = base
            n = 1
            while stem.casefold() in used:
                n += 1
                stem = f"{base} ({n})"
            used.add(stem.casefold())
            rows = item.edited_segments()
            for ext, exporter in (EXPORTERS | DOCUMENTS).items():
                if ext not in formats:
                    continue
                z.writestr(f"{stem}.{ext}", exporter(rows, item.draft.get("include", True)))
    return output.getvalue()


FORMATS = ["txt", "srt", "vtt", "json", *DOCUMENTS]


def load_formats() -> list[str]:
    """An empty selection is intentional, unlike missing or invalid settings."""
    try:
        values = json.loads((root() / "formats.json").read_text(encoding="utf8"))
        if isinstance(values, list) and all(ext in FORMATS for ext in values):
            return [ext for ext in FORMATS if ext in values]
    except (OSError, ValueError):
        pass
    return ["txt"]


def save_formats(formats: list[str]) -> None:
    root().mkdir(parents=True, exist_ok=True)
    _write(root() / "formats.json", formats)

"""Large video must never rely on a static endpoint that rejects its size."""

from types import SimpleNamespace

from speaker_transcribe.ui import media


def test_large_mp4_uses_range_capable_media_manager(monkeypatch):
    item = media.Media("path", "clip.mp4", "clip.mp4", 259038195)
    calls = []

    def add(*args):
        calls.append(args)
        return "/media/example.mp4"

    runtime = SimpleNamespace(media_file_mgr=SimpleNamespace(add=add))
    monkeypatch.setattr(media.st.runtime, "exists", lambda: True)
    monkeypatch.setattr(media.st.runtime, "get_instance", lambda: runtime)
    assert media.player_src(item) == "media/example.mp4"
    assert calls == [("clip.mp4", "video/mp4", "recording-player")]


def test_large_mkv_uses_cached_audio_without_publishing_original(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "STATIC_DIR", tmp_path)
    monkeypatch.setattr(media, "static_serving_works", lambda: True)
    monkeypatch.setattr(media, "_preview_key", lambda item: "sample")
    item = media.Media("path", "clip.mkv", "clip.mkv", 503 * 1024**2)
    (tmp_path / "preview_sample.mp3").write_bytes(b"mp3")
    assert media.player_src(item) == "app/static/preview_sample.mp3"


def test_preview_cleanup_is_per_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "STATIC_DIR", tmp_path)
    monkeypatch.setattr(media, "_preview_key", lambda item: "sample")
    for name in ("sample.mp4", "sample.audio.mp4", "sample.mp3", "other.mp3"):
        (tmp_path / f"preview_{name}").touch()
    media.discard_previews(media.Media("bytes", b"data", "clip.mp4", 4))
    assert [p.name for p in tmp_path.iterdir()] == ["preview_other.mp3"]

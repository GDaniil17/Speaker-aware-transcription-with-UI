"""HTTP API: authentication, validation and response formats (pipeline stubbed)."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from speaker_transcribe import api, pipeline  # noqa: E402
from speaker_transcribe.transcript import TranscriptSegment  # noqa: E402

AUTH = {"Authorization": "Bearer secret"}
SEGMENTS = [
    TranscriptSegment(0.0, 1.5, "Speaker 1", "Сәлем!"),
    TranscriptSegment(1.5, 3.0, "Speaker 2", "Hello."),
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_TOKEN", "secret")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("GPUS", "none")  # run in this process, where the stub applies
    monkeypatch.setenv("WARMUP", "0")
    seen = []

    def run(settings):
        seen.append(settings)
        with open(settings.input_path, "rb") as f:
            assert f.read() == b"audio"
        return SEGMENTS

    monkeypatch.setattr(pipeline, "run_pipeline", run)
    with TestClient(api.app) as test_client:
        test_client.seen = seen
        yield test_client


def post(client, headers=AUTH, content=b"audio", **form):
    return client.post(
        "/transcribe", headers=headers, files={"file": ("call.mp3", content)}, data=form
    )


def test_health_needs_no_token(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["default_model"] == "gigaam-multilingual-v2-rnnt"


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "secret"}]
)
def test_transcribe_requires_the_bearer_token(client, headers):
    assert post(client, headers=headers).status_code == 401
    assert client.seen == []


def test_json_response_and_settings(client):
    response = post(client, language="kk", max_speakers="3")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == "gigaam-multilingual-v2-rnnt" and body["language"] == "kk"
    assert body["speakers"] == ["Speaker 1", "Speaker 2"]
    assert body["segments"][0] == {
        "start": 0.0,
        "end": 1.5,
        "speaker": "Speaker 1",
        "text": "Сәлем!",
    }
    (settings,) = client.seen
    assert settings.stall_timeout == 0  # in-process, so the model stays loaded
    assert (settings.min_speakers, settings.max_speakers, settings.diarize) == (1, 3, True)


def test_text_formats(client):
    response = post(client, response_format="srt")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-subrip")
    assert "Сәлем!" in response.text and "-->" in response.text


@pytest.mark.parametrize(
    "form,status",
    [
        ({"model": "gigaam-v9"}, 400),
        ({"model": "gigaam-v4-rnnt", "language": "kk"}, 400),  # v4: ru/en only
        ({"engine": "nope"}, 400),
        ({"min_speakers": "4", "max_speakers": "2"}, 400),
        ({"response_format": "docx"}, 422),
    ],
)
def test_bad_requests_are_rejected_before_running(client, form, status):
    assert post(client, **form).status_code == status
    assert client.seen == []


def test_upload_limits(client, monkeypatch):
    assert post(client, content=b"").status_code == 400
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 3)
    assert post(client).status_code == 413


def test_undecodable_upload_is_a_client_error(client, monkeypatch):
    def fail(settings):
        raise RuntimeError("ffmpeg failed:\nInvalid data found")

    monkeypatch.setattr(pipeline, "run_pipeline", fail)
    assert post(client).status_code == 422


def test_diarization_without_token_or_cached_model(client, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr("speaker_transcribe.hub.local_repo_snapshot", lambda *a, **k: None)
    assert post(client).status_code == 503
    assert post(client, diarize="false").status_code == 200


def test_server_refuses_to_start_without_a_token(monkeypatch):
    monkeypatch.setenv("GPUS", "none")
    monkeypatch.setenv("WARMUP", "0")
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.delenv("ALLOW_UNAUTHENTICATED", raising=False)
    with pytest.raises(RuntimeError, match="API_TOKEN"), TestClient(api.app):
        pass
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED", "1")
    with TestClient(api.app) as unauthenticated:
        assert unauthenticated.get("/health").status_code == 200


def test_swagger_ui_is_served_from_local_files(client):
    page = client.get("/docs").text
    assert "/static/swagger-ui/swagger-ui-bundle.js" in page and "cdn" not in page.lower()
    script = client.get("/static/swagger-ui/swagger-ui-bundle.js")
    assert script.status_code == 200 and len(script.content) > 100_000
    assert client.get("/static/swagger-ui/swagger-ui.css").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "HTTPBearer" in schema["components"]["securitySchemes"]


def test_one_worker_per_gpu_slot(monkeypatch):
    import asyncio

    monkeypatch.setenv("GPUS", "0,1")
    monkeypatch.setenv("WORKERS_PER_GPU", "2")
    monkeypatch.setenv("WARMUP", "0")
    pool = api._Pool()

    async def start():
        await pool.start()
        return pool.free.qsize()

    try:
        assert asyncio.run(start()) == 4
        assert [slot.gpu for slot in pool.slots] == ["0", "0", "1", "1"]
        assert all(slot.executor is not None for slot in pool.slots)
    finally:
        pool.stop()


@pytest.mark.parametrize("value,expected", [("none", []), ("0, 2", ["0", "2"]), ("cpu", [])])
def test_gpu_selection(monkeypatch, value, expected):
    monkeypatch.setenv("GPUS", value)
    assert api._gpu_ids() == expected

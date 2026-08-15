"""Smoke tests for the API endpoints (TTS, voices, generations, users, auth)."""

from __future__ import annotations

import io
import json
import wave
import zipfile
from io import BytesIO

from fastapi.testclient import TestClient

from tests.conftest import create_api_key_for_user, create_user

SAMPLE_RATE = 48000


def _make_wav() -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 2400)
    return buf.getvalue()


def test_health(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["backend"] == "dummy"


def test_speech_requires_api_key(client: TestClient):
    response = client.post("/v1/audio/speech", json={"input": "hello"})
    assert response.status_code == 401


def test_speech_returns_wav(client: TestClient, db):
    user = create_user(db, "api@example.com", "secret")
    token = create_api_key_for_user(db, user)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hello world"},
        headers={"X-API-Key": token},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    audio = response.content
    with wave.open(BytesIO(audio), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE


def test_speech_streaming_sse(client: TestClient, db):
    user = create_user(db, "stream@example.com", "secret")
    token = create_api_key_for_user(db, user)

    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hello stream", "stream": True, "mode": "design"},
        headers={"X-API-Key": token},
    )
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    body = response.text
    assert "data: [DONE]" in body
    assert "pcm16" in body


def test_speech_with_control(client: TestClient, db):
    user = create_user(db, "control@example.com", "secret")
    token = create_api_key_for_user(db, user)

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "Hello there",
            "mode": "design",
            "control": "A calm, deep male narrator",
            "cfg_value": 2.0,
            "inference_timesteps": 10,
        },
        headers={"X-API-Key": token},
    )
    assert response.status_code == 200
    with wave.open(BytesIO(response.content), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE


def test_voice_clone_and_use(client: TestClient, db):
    user = create_user(db, "clone@example.com", "secret")
    token = create_api_key_for_user(db, user)

    # Create a cloned voice
    response = client.post(
        "/api/v1/voices",
        data={"name": "Clone", "transcript": "hello world"},
        files={"audio": ("ref.wav", _make_wav(), "audio/wav")},
        headers={"X-API-Key": token},
    )
    assert response.status_code == 201
    voice = response.json()
    assert voice["name"] == "Clone"
    assert voice["sample_rate"] == 24000

    # Synthesize with the cloned voice
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Using cloned voice", "voice": str(voice["id"])},
        headers={"X-API-Key": token},
    )
    assert response.status_code == 200

    # List voices
    response = client.get("/api/v1/voices", headers={"X-API-Key": token})
    assert response.status_code == 200
    assert len(response.json()) == 1

    # Delete voice
    response = client.delete("/api/v1/voices/" + str(voice["id"]), headers={"X-API-Key": token})
    assert response.status_code == 204


def test_transcribe_unavailable_with_dummy(client: TestClient, db):
    user = create_user(db, "asr@example.com", "secret")
    token = create_api_key_for_user(db, user)

    response = client.post(
        "/api/v1/voices/transcribe",
        files={"audio": ("ref.wav", _make_wav(), "audio/wav")},
        headers={"X-API-Key": token},
    )
    assert response.status_code == 503


def test_generations_export(client: TestClient, db):
    user = create_user(db, "export@example.com", "secret")
    token = create_api_key_for_user(db, user)

    client.post("/v1/audio/speech", json={"input": "first"}, headers={"X-API-Key": token})
    client.post("/v1/audio/speech", json={"input": "second"}, headers={"X-API-Key": token})

    response = client.get("/api/v1/generations", headers={"X-API-Key": token})
    assert response.status_code == 200
    assert len(response.json()) == 2

    response = client.get("/api/v1/generations/export/text", headers={"X-API-Key": token})
    assert response.status_code == 200
    assert "first" in response.text
    assert "second" in response.text

    response = client.get("/api/v1/generations/export/csv", headers={"X-API-Key": token})
    assert response.status_code == 200
    assert "input_text" in response.text


def test_generations_export_zip(client: TestClient, db):
    user = create_user(db, "zip@example.com", "secret")
    token = create_api_key_for_user(db, user)

    client.post("/v1/audio/speech", json={"input": "first"}, headers={"X-API-Key": token})
    client.post("/v1/audio/speech", json={"input": "second"}, headers={"X-API-Key": token})

    response = client.get("/api/v1/generations/export/zip", headers={"X-API-Key": token})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        manifest = json.loads(zf.read("manifest.json"))
        assert len(manifest["generations"]) == 2
        for gen in manifest["generations"]:
            assert gen["wav_file"] in names
            assert gen["text"] in ("first", "second")


def test_user_management_by_admin(client: TestClient, db):
    admin = create_user(db, "admin@example.com", "secret", role="admin")
    token = create_api_key_for_user(db, admin)

    response = client.post(
        "/api/v1/users",
        json={"email": "new@example.com", "password": "newpass", "role": "user"},
        headers={"X-API-Key": token},
    )
    assert response.status_code == 201

    response = client.get("/api/v1/users", headers={"X-API-Key": token})
    assert response.status_code == 200
    emails = {u["email"] for u in response.json()}
    assert "new@example.com" in emails


def test_user_cannot_access_admin(client: TestClient, db):
    user = create_user(db, "plain@example.com", "secret")
    token = create_api_key_for_user(db, user)

    response = client.get("/api/v1/users", headers={"X-API-Key": token})
    assert response.status_code == 403

"""Smoke tests for browser-facing pages and forms."""

from __future__ import annotations

import io
import json
import wave
import zipfile
from io import BytesIO

from fastapi.testclient import TestClient

from voxcpm_tts_server.app_settings import set_registration_allowed
from voxcpm_tts_server.database import Generation, User
from tests.conftest import create_user, login_client, submit_web_tts


def _make_wav() -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 2400)
    return buf.getvalue()


def test_public_pages(client: TestClient):
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200


def test_dashboard_requires_login(client: TestClient):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/login"


def test_register_and_login(client: TestClient):
    response = client.post(
        "/register",
        data={"email": "web@example.com", "password": "secret", "full_name": "Web User"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/"


def test_registration_disabled(client: TestClient, db):
    set_registration_allowed(db, False)

    response = client.get("/register")
    assert response.status_code == 200
    assert "Self-registration is disabled" in response.text

    response = client.post(
        "/register",
        data={"email": "blocked@example.com", "password": "secret"},
        follow_redirects=False,
    )
    assert "Self-registration is disabled" in response.text
    assert db.query(User).filter(User.email == "blocked@example.com").first() is None


def test_admin_can_toggle_registration(client: TestClient, db):
    admin = create_user(db, "toggleadmin@example.com", "secret", role="admin")
    login_client(client, "toggleadmin@example.com", "secret")

    response = client.get("/users")
    assert "Self-registration is currently" in response.text

    response = client.post("/users/registration", follow_redirects=False)
    assert response.status_code == 303

    from voxcpm_tts_server.app_settings import registration_allowed

    assert registration_allowed(db) is False

    response = client.get("/register")
    assert "Self-registration is disabled" in response.text


def test_tts_page_renders_modes(client: TestClient, db):
    create_user(db, "ttspage@example.com", "secret")
    login_client(client, "ttspage@example.com", "secret")

    response = client.get("/tts")
    assert response.status_code == 200
    assert "Voice Design" in response.text
    assert "Controllable Cloning" in response.text
    assert "Ultimate Cloning" in response.text
    assert "control" in response.text
    assert "Auto-transcribe" in response.text


def test_tts_workflow(client: TestClient, db):
    create_user(db, "tts@example.com", "secret")
    login_client(client, "tts@example.com", "secret")

    submit_web_tts(
        client,
        data={"text": "Hello web", "mode": "design", "control": "A friendly voice"},
    )

    response = client.get("/generations")
    assert response.status_code == 200
    assert "Hello web" in response.text

    gen = db.query(Generation).order_by(Generation.id.desc()).first()
    assert gen is not None
    settings = json.loads(gen.settings_json)
    assert settings["mode"] == "design"
    assert settings["control"] == "A friendly voice"


def test_tts_workflow_with_uploaded_reference(client: TestClient, db):
    create_user(db, "ttsref@example.com", "secret")
    login_client(client, "ttsref@example.com", "secret")

    submit_web_tts(
        client,
        data={
            "text": "Clone me",
            "mode": "ultimate",
            "transcript": "hello world",
        },
        files={"reference_audio": ("ref.wav", _make_wav(), "audio/wav")},
    )


def test_generations_exports(client: TestClient, db):
    create_user(db, "exportweb@example.com", "secret")
    login_client(client, "exportweb@example.com", "secret")

    submit_web_tts(client, data={"text": "Export me"})

    text = client.get("/generations/export/text")
    assert text.status_code == 200
    assert "Export me" in text.text

    csv = client.get("/generations/export/csv")
    assert csv.status_code == 200
    assert "input_text" in csv.text

    zipped = client.get("/generations/export/zip")
    assert zipped.status_code == 200
    assert zipped.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        manifest = json.loads(zf.read("manifest.json"))
        assert len(manifest["generations"]) == 1
        assert manifest["generations"][0]["text"] == "Export me"
        assert manifest["generations"][0]["wav_file"] in names


def test_voice_clone_page(client: TestClient, db):
    create_user(db, "voice@example.com", "secret")
    login_client(client, "voice@example.com", "secret")

    response = client.get("/voices/new")
    assert response.status_code == 200

    response = client.post(
        "/voices/new",
        data={"name": "Web Clone", "transcript": "hello"},
        files={"audio": ("ref.wav", _make_wav(), "audio/wav")},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert response.headers["location"] == "/voices"

    response = client.get("/voices")
    assert "Web Clone" in response.text


def test_settings_api_keys(client: TestClient, db):
    create_user(db, "settings@example.com", "secret")
    login_client(client, "settings@example.com", "secret")

    response = client.post("/settings/api-keys", data={"name": "web-key"}, follow_redirects=False)
    assert response.status_code == 200
    assert "vox_" in response.text


def test_admin_user_page(client: TestClient, db):
    create_user(db, "admin2@example.com", "secret", role="admin")
    login_client(client, "admin2@example.com", "secret")

    response = client.get("/users")
    assert response.status_code == 200
    assert "Create user" in response.text


def test_non_admin_cannot_see_users(client: TestClient, db):
    create_user(db, "noadmin@example.com", "secret")
    login_client(client, "noadmin@example.com", "secret")

    response = client.get("/users", follow_redirects=False)
    assert response.status_code == 403


def test_admin_sees_all_generations(client: TestClient, db):
    alice = create_user(db, "alice@example.com", "secret")
    bob = create_user(db, "bob@example.com", "secret")
    create_user(db, "admin3@example.com", "secret", role="admin")

    login_client(client, "alice@example.com", "secret")
    submit_web_tts(client, data={"text": "Alice was here"})
    client.get("/logout")

    login_client(client, "bob@example.com", "secret")
    submit_web_tts(client, data={"text": "Bob was here"})
    client.get("/logout")

    login_client(client, "admin3@example.com", "secret")
    response = client.get("/generations")
    assert "Alice was here" in response.text
    assert "Bob was here" in response.text
    assert "All users" in response.text

    response = client.get("/generations", params={"user_id": alice.id})
    assert "Alice was here" in response.text
    assert "Bob was here" not in response.text

    response = client.get("/generations", params={"q": "Bob"})
    assert "Bob was here" in response.text
    assert "Alice was here" not in response.text


def test_admin_sees_all_voices(client: TestClient, db):
    create_user(db, "va@example.com", "secret")
    create_user(db, "vb@example.com", "secret")
    create_user(db, "vadmin@example.com", "secret", role="admin")

    login_client(client, "va@example.com", "secret")
    client.post(
        "/voices/new",
        data={"name": "Alice Voice", "transcript": "hello"},
        files={"audio": ("ref.wav", _make_wav(), "audio/wav")},
        follow_redirects=False,
    )
    client.get("/logout")

    login_client(client, "vb@example.com", "secret")
    client.post(
        "/voices/new",
        data={"name": "Bob Voice", "transcript": "world"},
        files={"audio": ("ref.wav", _make_wav(), "audio/wav")},
        follow_redirects=False,
    )
    client.get("/logout")

    login_client(client, "vadmin@example.com", "secret")
    response = client.get("/voices")
    assert "Alice Voice" in response.text
    assert "Bob Voice" in response.text

    response = client.get("/voices", params={"q": "world"})
    assert "Bob Voice" in response.text
    assert "Alice Voice" not in response.text

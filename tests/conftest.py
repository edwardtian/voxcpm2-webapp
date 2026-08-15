"""Shared fixtures and helpers for the test suite."""

from __future__ import annotations

import os
import tempfile
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from voxcpm_tts_server.auth import generate_api_key, hash_api_key, hash_password, key_prefix
from voxcpm_tts_server.config import Settings, get_settings
from voxcpm_tts_server.database import ApiKey, Base, User, get_engine, get_session_factory, init_db
from voxcpm_tts_server.dependencies import get_db
from voxcpm_tts_server.main import create_app


def _make_settings(tmp_dir: str) -> Settings:
    os.environ["DATABASE_URL"] = "sqlite:///:memory:"
    os.environ["UPLOAD_DIR"] = tmp_dir
    os.environ["SECRET_KEY"] = "test-secret-key-not-for-production"
    os.environ["TTS_BACKEND"] = "dummy"
    os.environ["ADMIN_EMAIL"] = ""
    os.environ["ADMIN_PASSWORD"] = ""
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture(scope="session")
def session_settings() -> Settings:
    with tempfile.TemporaryDirectory() as tmp:
        yield _make_settings(tmp)


@pytest.fixture
def settings(session_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Per-test settings backed by a fresh temporary upload directory."""
    tmp = tempfile.mkdtemp()
    monkeypatch.setenv("DATABASE_URL", session_settings.database_url)
    monkeypatch.setenv("UPLOAD_DIR", tmp)
    monkeypatch.setenv("SECRET_KEY", session_settings.secret_key)
    monkeypatch.setenv("TTS_BACKEND", session_settings.tts_backend)
    monkeypatch.setenv("ADMIN_EMAIL", "")
    monkeypatch.setenv("ADMIN_PASSWORD", "")
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture
def app(settings: Settings):
    """Fresh FastAPI app with an empty in-memory database."""
    application = create_app()
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    init_db(engine)
    SessionLocal = get_session_factory(engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    application.dependency_overrides[get_db] = override_get_db
    return application


@pytest.fixture
def client(app) -> Generator[TestClient, None, None]:
    with TestClient(app) as c:
        yield c


@pytest.fixture
def db(app, settings: Settings) -> Generator[Session, None, None]:
    engine = get_engine()
    SessionLocal = get_session_factory(engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def create_user(db: Session, email: str, password: str, role: str = "user", is_active: bool = True) -> User:
    user = User(
        email=email,
        hashed_password=hash_password(password),
        full_name="Test User",
        role=role,
        is_active=is_active,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def login_client(client: TestClient, email: str, password: str) -> None:
    response = client.post("/login", data={"email": email, "password": password}, follow_redirects=False)
    assert response.status_code == 303, response.text


def submit_web_tts(client: TestClient, data: dict, files=None) -> str:
    """Submit the web TTS form and wait for its background job to finish."""
    import time

    response = client.post("/tts", data=data, files=files, follow_redirects=False)
    assert response.status_code == 303, response.text
    location = response.headers["location"]
    assert location.startswith("/tts/jobs/"), location
    job_id = location.rstrip("/").split("/")[-1]
    deadline = time.time() + 15
    while time.time() < deadline:
        snapshot = client.get("/tts/jobs/" + job_id + "/status").json()
        if snapshot["state"] in ("done", "failed"):
            assert snapshot["state"] == "done", snapshot
            return job_id
        time.sleep(0.05)
    raise AssertionError("TTS job did not finish in time")


def create_api_key_for_user(db: Session, user: User) -> str:
    token = generate_api_key()
    key = ApiKey(
        user_id=user.id,
        key_hash=hash_api_key(token),
        prefix=key_prefix(token),
        name="test-key",
    )
    db.add(key)
    db.commit()
    return token

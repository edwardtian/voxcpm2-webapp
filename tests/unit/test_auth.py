"""Unit tests for authentication and security helpers."""

from voxcpm_tts_server.auth import (
    authenticate_user,
    generate_api_key,
    hash_api_key,
    hash_password,
    key_prefix,
    verify_password,
)


def test_password_hashing_roundtrip():
    password = "hunter2"
    hashed = hash_password(password)
    assert hashed != password
    assert verify_password(password, hashed)
    assert not verify_password("wrong", hashed)


def test_api_key_format_and_hashing():
    key = generate_api_key()
    assert key.startswith("vox_")
    hashed = hash_api_key(key)
    assert len(hashed) == 64
    assert key_prefix(key) == key[:12]


def test_authenticate_user(db):
    from tests.conftest import create_user

    user = create_user(db, "unit@example.com", "secret")
    found = authenticate_user(db, "unit@example.com", "secret")
    assert found is not None
    assert found.id == user.id

    assert authenticate_user(db, "unit@example.com", "bad") is None
    assert authenticate_user(db, "missing@example.com", "secret") is None


def test_authenticate_inactive_user(db):
    from tests.conftest import create_user

    create_user(db, "inactive@example.com", "secret", is_active=False)
    assert authenticate_user(db, "inactive@example.com", "secret") is None

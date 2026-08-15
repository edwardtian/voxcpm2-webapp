"""Unit tests for admin-configurable app settings."""

from voxcpm_tts_server.app_settings import (
    registration_allowed,
    set_registration_allowed,
)


def test_registration_allowed_default(db):
    assert registration_allowed(db) is True


def test_registration_allowed_override(db):
    set_registration_allowed(db, False)
    assert registration_allowed(db) is False
    set_registration_allowed(db, True)
    assert registration_allowed(db) is True

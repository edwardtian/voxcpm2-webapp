"""Admin-configurable application settings stored in the app_settings table."""

from __future__ import annotations

from sqlalchemy.orm import Session

from voxcpm_tts_server.config import get_settings
from voxcpm_tts_server.database import AppSetting

ALLOW_REGISTRATION_KEY = "allow_registration"


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def get_app_setting(db: Session, key: str, default: str | None = None) -> str | None:
    row = db.query(AppSetting).filter(AppSetting.key == key).first()
    return row.value if row else default


def set_app_setting(db: Session, key: str, value: str) -> None:
    row = db.query(AppSetting).filter(AppSetting.key == key).first()
    if row:
        row.value = value
    else:
        db.add(AppSetting(key=key, value=value))
    db.commit()


def registration_allowed(db: Session) -> bool:
    """Whether self-registration is enabled.

    A persisted admin setting overrides the ALLOW_REGISTRATION env default.
    """
    setting = get_app_setting(db, ALLOW_REGISTRATION_KEY)
    if setting is None:
        return bool(get_settings().allow_registration)
    return _parse_bool(setting, bool(get_settings().allow_registration))


def set_registration_allowed(db: Session, allowed: bool) -> None:
    set_app_setting(db, ALLOW_REGISTRATION_KEY, "true" if allowed else "false")

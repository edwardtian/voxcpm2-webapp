"""FastAPI dependencies for database sessions and authentication."""

from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from voxcpm_tts_server.auth import hash_api_key
from voxcpm_tts_server.database import ApiKey, User, get_engine, get_session_factory

_engine = None
_session_factory = None


def get_db() -> Session:
    global _engine, _session_factory
    if _engine is None:
        _engine = get_engine()
        from voxcpm_tts_server.database import init_db

        init_db(_engine)
    if _session_factory is None:
        _session_factory = get_session_factory(_engine)
    db = _session_factory()
    try:
        yield db
    finally:
        db.close()


def _extract_api_key(request: Request) -> str | None:
    header = request.headers.get("x-api-key")
    if header:
        return header.strip()
    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def get_current_api_user(request: Request, db: Session = Depends(get_db)) -> User:
    key = _extract_api_key(request)
    if not key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key header",
        )
    key_hash = hash_api_key(key)
    api_key = db.query(ApiKey).filter(
        ApiKey.key_hash == key_hash, ApiKey.is_active.is_(True)
    ).first()
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or revoked API key",
        )
    api_key.last_used_at = datetime.now(timezone.utc)
    db.commit()
    if not api_key.user or not api_key.user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )
    return api_key.user


def require_user(request: Request, db: Session = Depends(get_db)) -> User:
    user_id = request.session.get("user_id")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
            headers={"Location": "/login"},
            detail="Not authenticated",
        )
    user = db.get(User, user_id)
    if not user or not user.is_active:
        request.session.clear()
        raise HTTPException(
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
            headers={"Location": "/login"},
            detail="Not authenticated",
        )
    return user


def require_admin(user: User = Depends(require_user)) -> User:
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return user


def require_admin_api(api_user: User = Depends(get_current_api_user)) -> User:
    if api_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return api_user


def optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    try:
        return require_user(request, db)
    except HTTPException:
        return None

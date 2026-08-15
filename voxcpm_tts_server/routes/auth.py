"""API-key management endpoints."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from voxcpm_tts_server.auth import generate_api_key, hash_api_key, key_prefix
from voxcpm_tts_server.database import ApiKey, User
from voxcpm_tts_server.dependencies import get_current_api_user, get_db
from voxcpm_tts_server.schemas import ApiKeyCreate, ApiKeyCreated, ApiKeyOut

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@router.get("/api-keys", response_model=list[ApiKeyOut])
def list_api_keys(
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    return db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc()).all()


@router.post("/api-keys", response_model=ApiKeyCreated, status_code=status.HTTP_201_CREATED)
def create_api_key(
    payload: ApiKeyCreate,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    token = generate_api_key()
    api_key = ApiKey(
        user_id=user.id,
        key_hash=hash_api_key(token),
        prefix=key_prefix(token),
        name=payload.name,
    )
    db.add(api_key)
    db.commit()
    db.refresh(api_key)
    data = ApiKeyOut.model_validate(api_key).model_dump()
    data["token"] = token
    return ApiKeyCreated(**data)


@router.delete("/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def revoke_api_key(
    key_id: int,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    api_key = db.query(ApiKey).filter(ApiKey.id == key_id, ApiKey.user_id == user.id).first()
    if not api_key:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="API key not found")
    db.delete(api_key)
    db.commit()
    return None

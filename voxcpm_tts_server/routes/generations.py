"""Generated audio / text export endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse, PlainTextResponse, Response
from sqlalchemy.orm import Session

from voxcpm_tts_server.database import Generation, User
from voxcpm_tts_server.dependencies import get_current_api_user, get_db
from voxcpm_tts_server.export import csv_export, text_export, zip_export
from voxcpm_tts_server.schemas import GenerationOut

router = APIRouter(prefix="/api/v1/generations", tags=["generations"])


@router.get("", response_model=list[GenerationOut])
def list_generations(
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return gens


@router.get("/{generation_id}/audio")
def get_generation_audio(
    generation_id: int,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    gen = db.query(Generation).filter(Generation.id == generation_id, Generation.user_id == user.id).first()
    if not gen:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Generation not found")
    path = Path(gen.audio_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file not found")
    return FileResponse(path, media_type="audio/wav", filename="generation_" + str(gen.id) + ".wav")


@router.delete("/{generation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_generation(
    generation_id: int,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    gen = db.query(Generation).filter(Generation.id == generation_id, Generation.user_id == user.id).first()
    if not gen:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Generation not found")
    db.delete(gen)
    db.commit()
    return None


@router.get("/export/text")
def export_text(
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return PlainTextResponse(text_export(gens), media_type="text/plain")


@router.get("/export/csv")
def export_csv(
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return Response(
        content=csv_export(gens),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=generations.csv"},
    )


@router.get("/export/zip")
def export_zip(
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return Response(
        content=zip_export(gens),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=generations.zip"},
    )

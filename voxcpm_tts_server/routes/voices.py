"""Voice clone and voice management endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from voxcpm_tts_server.config import get_settings
from voxcpm_tts_server.database import User, Voice
from voxcpm_tts_server.dependencies import get_current_api_user, get_db
from voxcpm_tts_server.schemas import TranscribeResponse, VoiceOut
from voxcpm_tts_server.services.tts import get_tts_backend, save_uploaded_wav, wav_info

router = APIRouter(prefix="/api/v1/voices", tags=["voices"])


def _voice_dir(voice_id: int) -> Path:
    return Path(get_settings().upload_dir) / "voices" / str(voice_id)


@router.get("", response_model=list[VoiceOut])
def list_voices(
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    voices = db.query(Voice).filter(Voice.user_id == user.id).order_by(Voice.created_at.desc()).all()
    return voices


@router.post("", response_model=VoiceOut, status_code=status.HTTP_201_CREATED)
def create_voice(
    name: str = Form(...),
    description: str | None = Form(None),
    transcript: str | None = Form(None),
    audio: UploadFile = File(...),
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    if not audio.content_type or not audio.content_type.startswith("audio/"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file must be audio")

    voice = Voice(
        user_id=user.id,
        name=name,
        description=description,
        transcript=transcript,
        audio_path="",
    )
    db.add(voice)
    db.commit()
    db.refresh(voice)

    dest_dir = _voice_dir(voice.id)
    audio_path = dest_dir / "ref.wav"

    try:
        data = audio.file.read()
        save_uploaded_wav(data, audio_path)
        info = wav_info(audio_path)
        if info:
            voice.sample_rate, voice.duration_ms = info
    except HTTPException:
        raise
    except Exception as exc:
        db.delete(voice)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not process audio: " + str(exc),
        ) from exc

    voice.audio_path = str(audio_path)
    db.commit()
    db.refresh(voice)
    return voice


@router.get("/{voice_id}", response_model=VoiceOut)
def get_voice(
    voice_id: int,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    voice = db.query(Voice).filter(Voice.id == voice_id, Voice.user_id == user.id).first()
    if not voice:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Voice not found")
    return voice


@router.delete("/{voice_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_voice(
    voice_id: int,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    voice = db.query(Voice).filter(Voice.id == voice_id, Voice.user_id == user.id).first()
    if not voice:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Voice not found")
    db.delete(voice)
    db.commit()
    return None


@router.post("/transcribe", response_model=TranscribeResponse)
def transcribe_audio(
    audio: UploadFile = File(...),
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    """Transcribe a reference clip with SenseVoice (requires the local backend)."""
    settings = get_settings()
    backend = get_tts_backend()
    tmp_dir = Path(settings.upload_dir) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / ("transcribe_" + str(user.id) + ".wav")
    try:
        data = audio.file.read()
        save_uploaded_wav(data, tmp_path)
        text = backend.transcribe(tmp_path)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Transcription failed: " + str(exc),
        ) from exc
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return TranscribeResponse(text=text)

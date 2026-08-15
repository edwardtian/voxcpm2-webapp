"""OpenAI-compatible audio endpoints."""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session

from voxcpm_tts_server.config import get_settings
from voxcpm_tts_server.database import Generation, User, Voice
from voxcpm_tts_server.dependencies import get_current_api_user, get_db
from voxcpm_tts_server.schemas import HealthResponse, SpeechRequest
from voxcpm_tts_server.services.tts import float_to_wav_bytes, get_tts_backend, wav_duration_ms

logger = logging.getLogger(__name__)
router = APIRouter()

NL = chr(10)  # newline for SSE framing


def _references_for_voice(voice: Voice | None, request_refs: list[dict[str, Any]] | None):
    refs: list[dict[str, Any]] = []
    if voice and Path(voice.audio_path).exists():
        refs.append({"audio_path": str(voice.audio_path), "text": voice.transcript or ""})
    if request_refs:
        refs.extend(request_refs)
    return refs or None


def _generation_kwargs(body: SpeechRequest) -> dict[str, Any]:
    """VoxCPM2 generation parameters that get recorded on the generation row."""
    kwargs: dict[str, Any] = {
        "mode": body.mode,
        "control": body.control,
        "cfg_value": body.cfg_value,
        "inference_timesteps": body.inference_timesteps,
        "seed": body.seed,
        "normalize": body.normalize,
        "denoise": body.denoise,
        "max_new_tokens": body.max_new_tokens,
    }
    return {k: v for k, v in kwargs.items() if v is not None}


@router.get("/health", response_model=HealthResponse)
def health():
    settings = get_settings()
    backend = get_tts_backend()
    extra = backend.status()
    return HealthResponse(
        status="ok",
        backend=settings.tts_backend,
        version="0.1.0",
        model_loaded=bool(extra.get("model_loaded")),
        device=extra.get("device"),
        sample_rate=extra.get("sample_rate"),
    )


@router.post("/v1/audio/speech")
def speech(
    body: SpeechRequest,
    user: User = Depends(get_current_api_user),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    backend = get_tts_backend()

    voice: Voice | None = None
    if body.voice and body.voice.lower() not in ("default", "none", ""):
        try:
            voice_id = int(body.voice)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="voice must be a voice id or 'default'",
            ) from None
        voice = db.query(Voice).filter(Voice.id == voice_id, Voice.user_id == user.id).first()
        if not voice:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Voice not found")

    references = _references_for_voice(
        voice,
        [r.model_dump(exclude_none=True) for r in body.references] if body.references else None,
    )

    upload_root = Path(settings.upload_dir)
    gen_dir = upload_root / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    generation = Generation(
        user_id=user.id,
        voice_id=voice.id if voice else None,
        input_text=body.input,
        audio_path="",
        settings_json=json.dumps(_generation_kwargs(body), ensure_ascii=False),
    )
    db.add(generation)
    db.commit()
    db.refresh(generation)

    audio_path = gen_dir / (str(generation.id) + ".wav")

    synth_kwargs = dict(
        text=body.input,
        mode=body.mode,
        control=body.control,
        references=references,
        cfg_value=body.cfg_value if body.cfg_value is not None else 2.0,
        inference_timesteps=body.inference_timesteps if body.inference_timesteps is not None else 10,
        seed=body.seed,
        normalize=body.normalize,
        denoise=body.denoise,
        max_len=body.max_new_tokens if body.max_new_tokens is not None else 4096,
    )

    def _fail(exc: Exception) -> HTTPException:
        logger.exception("TTS synthesis failed")
        db.delete(generation)
        db.commit()
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TTS backend failed: " + str(exc),
        )

    if body.stream:

        def event_stream():
            sample_rate = backend.sample_rate
            try:
                meta = {
                    "audio": {"data": None, "format": "pcm16", "sample_rate": sample_rate},
                    "finish_reason": None,
                }
                yield "data: " + json.dumps(meta) + NL + NL
                chunks = []
                for chunk in backend.stream(**synth_kwargs):
                    arr = np.asarray(chunk, dtype=np.float32).squeeze()
                    pcm = np.clip(arr, -1.0, 1.0)
                    pcm = (pcm * 32767.0).astype("<i2").tobytes()
                    chunks.append(arr)
                    event = {
                        "audio": {"data": base64.b64encode(pcm).decode("ascii"), "format": "pcm16"},
                        "finish_reason": None,
                    }
                    yield "data: " + json.dumps(event) + NL + NL
                # Concatenate and persist the full WAV for history.
                full = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
                wav = float_to_wav_bytes(full, sample_rate)
                audio_path.write_bytes(wav)
                generation.audio_path = str(audio_path)
                generation.duration_ms = wav_duration_ms(wav)
                db.commit()
                yield "data: " + json.dumps({"finish_reason": "stop"}) + NL + NL
                yield "data: [DONE]" + NL + NL
            except Exception as exc:
                _fail(exc)
                yield "data: " + json.dumps({"error": str(exc)}) + NL + NL
                yield "data: [DONE]" + NL + NL

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Run through the single-worker job queue so concurrent requests cannot
    # pile up on the model lock; waiters beyond the queue capacity fail fast.
    from voxcpm_tts_server.services.jobs import QueueFullError, get_job_manager

    try:
        job = get_job_manager().submit(backend.synthesize, output_path=audio_path, **synth_kwargs)
    except QueueFullError as exc:
        db.delete(generation)
        db.commit()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    done = job.wait(timeout=get_settings().tts_api_timeout)
    if not done:
        db.delete(generation)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="TTS generation timed out after " + str(get_settings().tts_api_timeout) + "s",
        )
    if job.error:
        db.delete(generation)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TTS backend failed: " + str(job.error),
        )

    audio = job.result
    generation.audio_path = str(audio_path)
    generation.duration_ms = wav_duration_ms(audio)
    db.commit()

    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"Content-Disposition": "attachment; filename=generation_" + str(generation.id) + ".wav"},
    )

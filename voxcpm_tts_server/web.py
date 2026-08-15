"""Browser-facing HTML routes."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy import func
from sqlalchemy.orm import Session

from voxcpm_tts_server.app_settings import registration_allowed, set_registration_allowed
from voxcpm_tts_server.auth import (
    authenticate_user,
    generate_api_key,
    hash_api_key,
    hash_password,
    key_prefix,
    verify_password,
)
from voxcpm_tts_server.config import get_settings
from voxcpm_tts_server.database import ApiKey, Generation, User, Voice, get_engine, get_session_factory
from voxcpm_tts_server.services.jobs import QueueFullError, get_job_manager
from voxcpm_tts_server.dependencies import get_db, require_admin, require_user
from voxcpm_tts_server.export import csv_export, text_export, zip_export
from voxcpm_tts_server.services.tts import (
    DEFAULT_CFG_VALUE,
    DEFAULT_INFERENCE_TIMESTEPS,
    get_tts_backend,
    save_uploaded_wav,
    wav_duration_ms,
    wav_info,
)

logger = logging.getLogger(__name__)
router = APIRouter()

templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")


def _registration_allowed_global() -> bool:
    """Read the registration flag using its own DB session (for templates)."""
    from voxcpm_tts_server.database import get_engine, get_session_factory

    engine = get_engine()
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as db:
        return registration_allowed(db)


def _render(request: Request, name: str, context: dict[str, Any] | None = None):
    ctx = {
        "app_name": get_settings().app_name,
        "allow_registration": _registration_allowed_global(),
    }
    if context:
        ctx.update(context)
    return templates.TemplateResponse(request, name, ctx)


# --------------------------------------------------------------------- #
# Auth pages
# --------------------------------------------------------------------- #


@router.get("/login")
def login_page(request: Request):
    return _render(request, "login.html", {"error": None})


@router.post("/login")
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = authenticate_user(db, email, password)
    if not user:
        return _render(request, "login.html", {"error": "Invalid email or password"})
    request.session["user_id"] = user.id
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/register")
def register_page(request: Request, db: Session = Depends(get_db)):
    allowed = registration_allowed(db)
    if not allowed:
        return _render(
            request,
            "register.html",
            {"error": "Self-registration is disabled. Contact an administrator.", "allow_registration": False},
        )
    return _render(request, "register.html", {"error": None, "allow_registration": True})


@router.post("/register")
def register_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    full_name: str = Form(None),
    db: Session = Depends(get_db),
):
    if not registration_allowed(db):
        return _render(
            request,
            "register.html",
            {"error": "Self-registration is disabled. Contact an administrator.", "allow_registration": False},
        )
    if db.query(User).filter(User.email == email).first():
        return _render(request, "register.html", {"error": "Email already registered", "allow_registration": True})
    user = User(
        email=email,
        hashed_password=hash_password(password),
        full_name=full_name,
        role="user",
        is_active=True,
    )
    db.add(user)
    db.commit()
    request.session["user_id"] = user.id
    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/")
def dashboard(request: Request, user: User = Depends(require_user), db: Session = Depends(get_db)):
    voice_count = db.query(Voice).filter(Voice.user_id == user.id).count()
    gen_count = db.query(Generation).filter(Generation.user_id == user.id).count()
    key_count = db.query(ApiKey).filter(ApiKey.user_id == user.id).count()
    return _render(
        request,
        "dashboard.html",
        {
            "user": user,
            "voice_count": voice_count,
            "generation_count": gen_count,
            "key_count": key_count,
            "backend": get_settings().tts_backend,
        },
    )


# --------------------------------------------------------------------- #
# TTS pages
# --------------------------------------------------------------------- #


def _tts_defaults():
    return {
        "mode": "auto",
        "control": "",
        "text": "",
        "voice_id": "none",
        "transcript": "",
        "cfg_value": DEFAULT_CFG_VALUE,
        "inference_timesteps": DEFAULT_INFERENCE_TIMESTEPS,
        "seed": "",
        "use_random_seed": False,
        "normalize": True,
        "denoise": True,
    }


@router.get("/tts")
def tts_page(
    request: Request,
    voice_id: str | None = Query(None),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    voices = db.query(Voice).filter(Voice.user_id == user.id, Voice.is_active.is_(True)).all()
    form = _tts_defaults()
    if voice_id:
        form["voice_id"] = voice_id
    return _render(request, "tts.html", {"voices": voices, "error": None, "form": form})


@router.post("/tts")
async def tts_submit(
    request: Request,
    text: str = Form(...),
    mode: str = Form("auto"),
    control: str = Form(""),
    voice_id: str = Form("none"),
    transcript: str = Form(""),
    reference_audio: UploadFile | None = File(None),
    cfg_value: float = Form(DEFAULT_CFG_VALUE),
    inference_timesteps: int = Form(DEFAULT_INFERENCE_TIMESTEPS),
    seed: str = Form(""),
    use_random_seed: bool = Form(False),
    # NOTE: defaults are False because an unchecked HTML checkbox submits
    # nothing; the initial page state is controlled by _tts_defaults().
    normalize: bool = Form(False),
    denoise: bool = Form(False),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    voices = db.query(Voice).filter(Voice.user_id == user.id, Voice.is_active.is_(True)).all()

    def fail(message: str, form: dict[str, Any] | None = None):
        return _render(request, "tts.html", {"voices": voices, "error": message, "form": form or _tts_defaults()})

    form = _tts_defaults()
    form.update(
        mode=mode,
        control=control,
        text=text,
        voice_id=voice_id,
        transcript=transcript,
        cfg_value=cfg_value,
        inference_timesteps=inference_timesteps,
        seed=seed,
        use_random_seed=use_random_seed,
        normalize=normalize,
        denoise=denoise,
    )

    voice: Voice | None = None
    references: list[dict[str, Any]] | None = None
    if voice_id and voice_id.lower() not in ("none", "default", ""):
        try:
            vid = int(voice_id)
        except ValueError:
            return fail("Invalid voice selected", form)
        voice = db.query(Voice).filter(Voice.id == vid, Voice.user_id == user.id).first()
        if not voice:
            return fail("Voice not found", form)
        references = [{"audio_path": voice.audio_path, "text": voice.transcript or ""}]

    # Record the generation row first so history exists even when synthesis is slow.
    upload_root = Path(get_settings().upload_dir)
    gen_dir = upload_root / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    gen = Generation(
        user_id=user.id,
        voice_id=voice.id if voice else None,
        input_text=text,
        audio_path="",
        settings_json=json.dumps(
            {
                "backend": get_settings().tts_backend,
                "mode": mode,
                "control": control,
                "cfg_value": cfg_value,
                "inference_timesteps": inference_timesteps,
                "seed": seed or None,
                "normalize": normalize,
                "denoise": denoise,
            },
            ensure_ascii=False,
        ),
    )
    db.add(gen)
    db.commit()
    db.refresh(gen)

    # Ad-hoc reference clip uploaded straight on the TTS page.
    adhoc_ref_path: Path | None = None
    if reference_audio is not None and reference_audio.filename:
        if not reference_audio.content_type or not reference_audio.content_type.startswith("audio/"):
            db.delete(gen)
            db.commit()
            return fail("Please upload an audio file", form)
        refs_dir = upload_root / "refs"
        adhoc_ref_path = refs_dir / ("gen_" + str(gen.id) + ".wav")
        try:
            data = await reference_audio.read()
            save_uploaded_wav(data, adhoc_ref_path)
        except Exception as exc:
            db.delete(gen)
            db.commit()
            return fail("Could not process reference audio: " + str(exc), form)
        references = [{"audio_path": str(adhoc_ref_path), "text": transcript or ""}]

    if use_random_seed or not seed:
        import random

        seed_value = random.randint(0, 2**32 - 1)
    else:
        try:
            seed_value = int(seed)
        except ValueError:
            seed_value = None

    # Hand the synthesis to the single-worker job queue: the UI gets a status
    # page immediately and the server stays responsive while generation runs.
    synth_kwargs = dict(
        text=text,
        mode=mode,
        control=control or None,
        references=references,
        cfg_value=cfg_value,
        inference_timesteps=inference_timesteps,
        seed=seed_value,
        normalize=normalize,
        denoise=denoise,
    )

    try:
        job = get_job_manager().submit(
            _run_generation_job,
            gen.id,
            synth_kwargs,
            str(adhoc_ref_path) if adhoc_ref_path is not None else None,
        )
    except QueueFullError as exc:
        db.delete(gen)
        db.commit()
        if adhoc_ref_path is not None:
            adhoc_ref_path.unlink(missing_ok=True)
        return fail(str(exc), form)

    return RedirectResponse(url="/tts/jobs/" + job.id, status_code=status.HTTP_303_SEE_OTHER)


def _run_generation_job(generation_id: int, synth_kwargs: dict[str, Any], adhoc_ref_path: str | None) -> dict[str, Any]:
    """Runs on the queue worker thread: synthesize and persist the generation row.

    Uses its own DB session because the request-scoped session is gone by now.
    """
    settings = get_settings()
    engine = get_engine()
    SessionLocal = get_session_factory(engine)
    audio_path = Path(settings.upload_dir) / "generations" / (str(generation_id) + ".wav")
    try:
        backend = get_tts_backend()
        audio = backend.synthesize(output_path=audio_path, **synth_kwargs)
        duration_ms = wav_duration_ms(audio)
        with SessionLocal() as db:
            gen = db.get(Generation, generation_id)
            if gen is not None:
                gen.audio_path = str(audio_path)
                gen.duration_ms = duration_ms
                db.commit()
        return {"generation_id": generation_id, "duration_ms": duration_ms}
    except Exception:
        # Drop the pending row so history does not keep a broken entry.
        with SessionLocal() as db:
            gen = db.get(Generation, generation_id)
            if gen is not None:
                db.delete(gen)
                db.commit()
        raise
    finally:
        if adhoc_ref_path:
            try:
                Path(adhoc_ref_path).unlink(missing_ok=True)
            except OSError:
                pass


@router.get("/tts/jobs/{job_id}")
def tts_job_page(request: Request, job_id: str, user: User = Depends(require_user)):
    job = get_job_manager().get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return _render(request, "tts_job.html", {"job_id": job_id})


@router.get("/tts/jobs/{job_id}/status")
def tts_job_status(job_id: str, user: User = Depends(require_user)):
    snapshot = get_job_manager().snapshot(job_id)
    if snapshot is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return snapshot


@router.post("/tts/transcribe")
async def tts_transcribe(
    request: Request,
    audio: UploadFile = File(...),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Web-UI helper: transcribe a reference clip (SenseVoice)."""
    settings = get_settings()
    tmp_dir = Path(settings.upload_dir) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / ("transcribe_" + str(user.id) + ".wav")
    try:
        data = await audio.read()
        save_uploaded_wav(data, tmp_path)
        backend = get_tts_backend()
        text = backend.transcribe(tmp_path)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Transcription failed: " + str(exc)) from exc
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    return {"text": text}


# --------------------------------------------------------------------- #
# Voices
# --------------------------------------------------------------------- #


@router.get("/voices")
def voices_page(
    request: Request,
    user_id: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    q: str | None = Query(None),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    is_admin = user.role == "admin"
    query = db.query(Voice)
    if not is_admin:
        query = query.filter(Voice.user_id == user.id)
    else:
        if user_id:
            try:
                query = query.filter(Voice.user_id == int(user_id))
            except ValueError:
                pass
    if date_from:
        query = query.filter(func.date(Voice.created_at) >= date_from)
    if date_to:
        query = query.filter(func.date(Voice.created_at) <= date_to)
    if q:
        like = "%" + q + "%"
        query = query.filter(
            (Voice.name.ilike(like))
            | (Voice.description.ilike(like))
            | (Voice.transcript.ilike(like))
        )
    voices = query.order_by(Voice.created_at.desc()).all()
    users = db.query(User).order_by(User.email).all() if is_admin else []
    user_map = {u.id: u.email for u in users} if is_admin else {}
    return _render(
        request,
        "voices.html",
        {
            "voices": voices,
            "is_admin": is_admin,
            "users": users,
            "user_map": user_map,
            "filters": {"user_id": user_id or "", "date_from": date_from or "", "date_to": date_to or "", "q": q or ""},
        },
    )


@router.get("/voices/new")
def voice_new_page(request: Request, user: User = Depends(require_user)):
    return _render(request, "voice_new.html", {"error": None})


@router.post("/voices/new")
async def voice_new_submit(
    request: Request,
    name: str = Form(...),
    description: str = Form(None),
    transcript: str = Form(None),
    audio: UploadFile = File(...),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if not audio.content_type or not audio.content_type.startswith("audio/"):
        return _render(request, "voice_new.html", {"error": "Please upload an audio file"})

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

    dest_dir = Path(get_settings().upload_dir) / "voices" / str(voice.id)
    audio_path = dest_dir / "ref.wav"

    try:
        data = await audio.read()
        save_uploaded_wav(data, audio_path)
        info = wav_info(audio_path)
        if info:
            voice.sample_rate, voice.duration_ms = info
    except Exception as exc:
        db.delete(voice)
        db.commit()
        return _render(request, "voice_new.html", {"error": "Could not process audio: " + str(exc)})

    voice.audio_path = str(audio_path)
    db.commit()
    return RedirectResponse(url="/voices", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/voices/{voice_id}/audio")
def voice_audio(
    voice_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    voice = db.query(Voice).filter(Voice.id == voice_id).first()
    if not voice or (voice.user_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Voice not found")
    path = Path(voice.audio_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file not found")
    return FileResponse(path, media_type="audio/wav")


@router.post("/voices/{voice_id}/delete")
def voice_delete(voice_id: int, user: User = Depends(require_user), db: Session = Depends(get_db)):
    voice = db.query(Voice).filter(Voice.id == voice_id, Voice.user_id == user.id).first()
    if voice:
        db.delete(voice)
        db.commit()
    return RedirectResponse(url="/voices", status_code=status.HTTP_303_SEE_OTHER)


# --------------------------------------------------------------------- #
# Generations
# --------------------------------------------------------------------- #


@router.get("/generations")
def generations_page(
    request: Request,
    user_id: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    q: str | None = Query(None),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    is_admin = user.role == "admin"
    query = db.query(Generation)
    if not is_admin:
        query = query.filter(Generation.user_id == user.id)
    else:
        if user_id:
            try:
                query = query.filter(Generation.user_id == int(user_id))
            except ValueError:
                pass
    if date_from:
        query = query.filter(func.date(Generation.created_at) >= date_from)
    if date_to:
        query = query.filter(func.date(Generation.created_at) <= date_to)
    if q:
        query = query.filter(Generation.input_text.ilike("%" + q + "%"))
    gens = query.order_by(Generation.created_at.desc()).all()
    users = db.query(User).order_by(User.email).all() if is_admin else []
    user_map = {u.id: u.email for u in users} if is_admin else {}
    voice_query = db.query(Voice).all() if is_admin else db.query(Voice).filter(Voice.user_id == user.id).all()
    voice_map = {v.id: v.name for v in voice_query}
    return _render(
        request,
        "generations.html",
        {
            "generations": gens,
            "is_admin": is_admin,
            "users": users,
            "user_map": user_map,
            "voice_map": voice_map,
            "filters": {"user_id": user_id or "", "date_from": date_from or "", "date_to": date_to or "", "q": q or ""},
        },
    )


@router.get("/generations/export/text")
def generations_export_text(
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return PlainTextResponse(text_export(gens), media_type="text/plain")


@router.get("/generations/export/csv")
def generations_export_csv(
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return Response(
        content=csv_export(gens),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=generations.csv"},
    )


@router.get("/generations/export/zip")
def generations_export_zip(
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    gens = db.query(Generation).filter(Generation.user_id == user.id).order_by(Generation.created_at.desc()).all()
    return Response(
        content=zip_export(gens),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=generations.zip"},
    )


@router.post("/generations/{generation_id}/delete")
def generation_delete(
    generation_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    gen = db.query(Generation).filter(Generation.id == generation_id, Generation.user_id == user.id).first()
    if gen:
        db.delete(gen)
        db.commit()
    return RedirectResponse(url="/generations", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/generations/{generation_id}/audio")
def generation_audio(
    generation_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    gen = db.query(Generation).filter(Generation.id == generation_id).first()
    if not gen or (gen.user_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Generation not found")
    path = Path(gen.audio_path)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audio file not found")
    return FileResponse(path, media_type="audio/wav")


# --------------------------------------------------------------------- #
# Users (admin)
# --------------------------------------------------------------------- #


@router.get("/users")
def users_page(
    request: Request,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    users = db.query(User).order_by(User.created_at.desc()).all()
    return _render(
        request,
        "users.html",
        {"users": users, "error": None, "registration_enabled": registration_allowed(db)},
    )


@router.post("/users/registration")
def users_registration_toggle(
    request: Request,
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    set_registration_allowed(db, not registration_allowed(db))
    return RedirectResponse(url="/users", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/users")
def users_create(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    full_name: str = Form(None),
    role: str = Form("user"),
    admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if db.query(User).filter(User.email == email).first():
        users = db.query(User).order_by(User.created_at.desc()).all()
        return _render(request, "users.html", {"users": users, "error": "Email already registered"})
    user = User(
        email=email,
        hashed_password=hash_password(password),
        full_name=full_name,
        role=role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    return RedirectResponse(url="/users", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/users/{user_id}/toggle")
def users_toggle(user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if user and user.id != admin.id:
        user.is_active = not user.is_active
        db.commit()
    return RedirectResponse(url="/users", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/users/{user_id}/delete")
def users_delete(user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if user and user.id != admin.id:
        db.delete(user)
        db.commit()
    return RedirectResponse(url="/users", status_code=status.HTTP_303_SEE_OTHER)


# --------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------- #


@router.get("/settings")
def settings_page(
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc()).all()
    return _render(request, "settings.html", {"user": user, "keys": keys, "new_key": None, "error": None})


@router.post("/settings/api-keys")
def settings_create_key(
    request: Request,
    name: str = Form("default"),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    token = generate_api_key()
    key = ApiKey(
        user_id=user.id,
        key_hash=hash_api_key(token),
        prefix=key_prefix(token),
        name=name,
    )
    db.add(key)
    db.commit()
    db.refresh(key)
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc()).all()
    return _render(request, "settings.html", {"user": user, "keys": keys, "new_key": token, "error": None})


@router.post("/settings/api-keys/{key_id}/revoke")
def settings_revoke_key(
    key_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    key = db.query(ApiKey).filter(ApiKey.id == key_id, ApiKey.user_id == user.id).first()
    if key:
        db.delete(key)
        db.commit()
    return RedirectResponse(url="/settings", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/settings/password")
def settings_change_password(
    request: Request,
    current_password: str = Form(...),
    new_password: str = Form(...),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc()).all()
    if not verify_password(current_password, user.hashed_password):
        return _render(
            request,
            "settings.html",
            {"user": user, "keys": keys, "new_key": None, "error": "Current password is incorrect"},
        )
    user.hashed_password = hash_password(new_password)
    db.commit()
    return _render(
        request,
        "settings.html",
        {"user": user, "keys": keys, "new_key": None, "error": None, "message": "Password updated"},
    )

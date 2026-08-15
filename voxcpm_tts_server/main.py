"""FastAPI application factory and lifespan."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from voxcpm_tts_server.auth import hash_password
from voxcpm_tts_server.config import apply_cache_environment, get_settings
from voxcpm_tts_server.database import Generation, User, get_engine, init_db
from voxcpm_tts_server.dependencies import get_session_factory
from voxcpm_tts_server.routes import audio, auth, generations, users, voices

logger = logging.getLogger(__name__)


def seed_admin():
    settings = get_settings()
    if not settings.admin_email or not settings.admin_password:
        return
    engine = get_engine()
    session_factory = get_session_factory(engine)
    with session_factory() as db:
        existing = db.query(User).filter(User.email == settings.admin_email).first()
        if existing:
            return
        admin = User(
            email=settings.admin_email,
            hashed_password=hash_password(settings.admin_password),
            full_name="Administrator",
            role="admin",
            is_active=True,
        )
        db.add(admin)
        db.commit()
        logger.info("Seeded admin user: %s", settings.admin_email)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # Point HF / ModelScope caches into the project before anything imports
    # model libraries.
    apply_cache_environment(settings)
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    # Validate the configured backend early (does not load the model).
    from voxcpm_tts_server.services.tts import get_tts_backend

    get_tts_backend()
    engine = get_engine()
    init_db(engine)
    seed_admin()
    # Drop generation rows left pending by a previous interrupted run.
    with get_session_factory(engine)() as db:
        removed = db.query(Generation).filter(Generation.audio_path == "").delete()
        db.commit()
        if removed:
            logger.info("Removed %d pending generation record(s) from a previous run", removed)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.secret_key,
        max_age=3600 * 24 * 7,  # 7 days
        same_site="lax",
    )

    static_dir = Path(__file__).parent.parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # Audio inference endpoint mimics the OpenAI /v1/audio/speech shape.
    app.include_router(audio.router)
    app.include_router(voices.router)
    app.include_router(generations.router)
    app.include_router(users.router)
    app.include_router(auth.router)

    # Web UI routes are loaded after API routes.
    from voxcpm_tts_server.web import router as web_router

    app.include_router(web_router)

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        if request.url.path.startswith("/api/") or request.url.path.startswith("/v1/"):
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "Not found"}, status_code=404)
        return HTMLResponse("<h1>404 Not Found</h1><a href='/'>Home</a>", status_code=404)

    return app


app = create_app()

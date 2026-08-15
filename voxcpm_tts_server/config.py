"""Application settings loaded from environment / .env file."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "VoxCPM2 TTS Server"
    secret_key: str = "change-me-in-production"
    database_url: str = "sqlite:///./voxcpm2_tts.db"
    upload_dir: str = "./uploads"

    # TTS backend: local | dummy | http
    tts_backend: str = "local"
    tts_model_name: str = "./models/openbmb/VoxCPM2"
    tts_device: str = "auto"
    tts_load_denoiser: bool = True
    # "auto" enables torch.compile only on CUDA.
    tts_optimize: str = "auto"
    # Badcase detection re-runs the whole generation up to N times; on CPU each
    # attempt can take many minutes, so it is tunable.
    tts_retry_badcase: bool = True
    tts_retry_badcase_max_times: int = 3
    # Cap torch CPU threads (0 = torch default). Fewer threads can be faster
    # and leave the server responsive during long CPU generations.
    tts_cpu_threads: int = 16
    # Generation queue: max waiting jobs; API requests wait up to this long.
    tts_queue_maxsize: int = 8
    tts_api_timeout: int = 3600

    # http proxy backend
    http_tts_url: str = "http://localhost:8000/v1/audio/speech"
    http_tts_uploads_path: str = "/workspace/uploads"

    # ASR used by the "transcribe" helper (SenseVoiceSmall from ModelScope).
    asr_model: str = "iic/SenseVoiceSmall"
    asr_device: str = "auto"

    # Model / dataset cache locations. Kept inside the project.
    hf_home: str = "./.cache/hf"
    modelscope_cache: str = "./.cache/modelscope"
    modelscope_home: str = "./.cache/modelscope-home"

    # Seed admin on startup
    admin_email: str | None = None
    admin_password: str | None = None

    allow_registration: bool = True

    host: str = "0.0.0.0"
    port: int = 8808
    log_level: str = "info"


def apply_cache_environment(settings: Settings | None = None) -> None:
    """Point HF / ModelScope caches at the configured directories.

    Must run before importing the voxcpm package so weight downloads land in
    the project instead of the user home directory.
    """
    settings = settings or get_settings()
    hf_home = str(Path(settings.hf_home).resolve())
    ms_cache = str(Path(settings.modelscope_cache).resolve())
    ms_home = str(Path(settings.modelscope_home).resolve())
    os.makedirs(hf_home, exist_ok=True)
    os.makedirs(ms_cache, exist_ok=True)
    os.makedirs(ms_home, exist_ok=True)
    os.environ.setdefault("HF_HOME", hf_home)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", hf_home)
    # ModelScope has two locations: the model cache and the SDK config dir.
    os.environ.setdefault("MODELSCOPE_CACHE", ms_cache)
    os.environ.setdefault("MODELSCOPE_HOME", ms_home)
    # numba (used by librosa) JIT cache — avoid touching the home directory.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".cache/numba").resolve()))
    # Avoid noisy parallel-tokenizer warnings from the web workers.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@lru_cache
def get_settings() -> Settings:
    return Settings()

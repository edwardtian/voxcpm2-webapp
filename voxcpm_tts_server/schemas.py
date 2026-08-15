"""Pydantic request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class UserBase(BaseModel):
    email: str
    full_name: str | None = None
    role: str = "user"
    is_active: bool = True


class UserCreate(UserBase):
    password: str


class UserUpdate(BaseModel):
    full_name: str | None = None
    role: str | None = None
    is_active: bool | None = None


class UserOut(UserBase):
    model_config = ConfigDict(from_attributes=True)
    id: int
    created_at: datetime


class ApiKeyCreate(BaseModel):
    name: str | None = "default"


class ApiKeyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    prefix: str
    name: str | None
    is_active: bool
    last_used_at: datetime | None
    created_at: datetime


class ApiKeyCreated(ApiKeyOut):
    """Returned once when a key is created; contains the full secret."""

    token: str


class VoiceBase(BaseModel):
    name: str
    description: str | None = None
    transcript: str | None = None


class VoiceOut(VoiceBase):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: int
    audio_path: str
    sample_rate: int | None
    duration_ms: int | None
    is_active: bool
    created_at: datetime


class GenerationBase(BaseModel):
    input_text: str
    voice_id: int | None = None


class GenerationOut(GenerationBase):
    model_config = ConfigDict(from_attributes=True)
    id: int
    user_id: int
    audio_path: str
    duration_ms: int | None
    settings_json: str | None
    created_at: datetime


class ReferenceAudio(BaseModel):
    audio_path: str
    text: str | None = None


class SpeechRequest(BaseModel):
    input: str = Field(..., min_length=1, max_length=4000)
    voice: str | None = None  # voice id or "default"
    response_format: str = "wav"  # wav
    stream: bool = False
    # VoxCPM2-specific extensions
    mode: Literal["auto", "design", "controllable", "ultimate"] = "auto"
    control: str | None = None  # natural-language control instruction
    references: list[ReferenceAudio] | None = None
    cfg_value: float | None = Field(default=None, ge=0.0, le=10.0)
    inference_timesteps: int | None = Field(default=None, ge=1, le=100)
    seed: int | None = None
    normalize: bool = False
    denoise: bool = False
    max_new_tokens: int | None = Field(default=None, ge=1, le=8192)
    # OpenAI-compat fields accepted but unused by VoxCPM2
    speed: float | None = None
    temperature: float | None = None
    top_k: int | None = None


class HealthResponse(BaseModel):
    status: str
    backend: str
    version: str
    model_loaded: bool = False
    device: str | None = None
    sample_rate: int | None = None


class TranscribeResponse(BaseModel):
    text: str

"""TTS backend implementations: dummy, local (in-process VoxCPM2), http proxy.

All backends share one keyword-only interface so the API and web layers stay
backend-agnostic:

    synthesize(text, mode, control, references, output_path,
               cfg_value, inference_timesteps, seed, normalize, denoise,
               max_len) -> bytes          # 16-bit PCM WAV

    stream(...) -> Iterator[np.ndarray]   # float32 mono chunks (same sample rate)

"references" is an optional list of dicts with keys "audio_path" and
"text". The generation mode is one of "design" | "controllable" |
"ultimate" | "auto":

- design:        no reference audio; the control instruction describes the voice
- controllable:  reference audio clones the timbre, control steers the style
- ultimate:      reference audio + transcript -> audio-continuation cloning
- auto:          inferred from what was provided
"""

from __future__ import annotations

import io
import logging
import math
import re
import threading
import wave
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from voxcpm_tts_server.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_CFG_VALUE = 2.0
DEFAULT_INFERENCE_TIMESTEPS = 10
DEFAULT_SAMPLE_RATE = 48_000  # VoxCPM2 native output rate
VALID_MODES = ("auto", "design", "controllable", "ultimate")


# --------------------------------------------------------------------- #
# WAV helpers
# --------------------------------------------------------------------- #


def is_denoiser_library_error(exc: BaseException) -> bool:
    """True when an exception is a reference-denoiser environment failure.

    The ZipEnhancer path decodes audio through torchcodec, which needs system
    FFmpeg libraries; in minimal environments that raises a loud RuntimeError.
    Matching this lets callers retry without enhancement instead of failing
    the whole generation.
    """
    message = str(exc).lower()
    return any(
        token in message
        for token in ("denois", "torchcodec", "libtorchcodec", "ffmpeg", "libavutil", "audiodecoder")
    )


def float_to_wav_bytes(audio: Any, sample_rate: int) -> bytes:
    """Convert a float32 mono numpy array to 16-bit PCM WAV bytes."""
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.squeeze()
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def wav_duration_ms(audio: bytes) -> int | None:
    try:
        with wave.open(io.BytesIO(audio), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate:
                return int(frames / rate * 1000)
    except Exception:
        pass
    return None


def wav_info(path) -> tuple | None:
    """Return (sample_rate, duration_ms) for a WAV file on disk."""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getframerate(), int(wf.getnframes() / wf.getframerate() * 1000)
    except Exception:
        return None


def save_uploaded_wav(data: bytes, dest) -> None:
    """Validate uploaded bytes are playable audio and store them.

    Re-encodes through soundfile so browser-recorded or non-canonical WAVs are
    normalized to 16-bit PCM mono that VoxCPM2 (and the wave module) can read.
    """
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if audio.shape[1] > 1:
        audio = audio.mean(axis=1)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), audio, sr, subtype="PCM_16", format="WAV")


# --------------------------------------------------------------------- #
# Backend interface
# --------------------------------------------------------------------- #


class TTSBackend(ABC):
    name = "abstract"

    @abstractmethod
    def synthesize(
        self,
        *,
        text: str,
        mode: str = "auto",
        control: str | None = None,
        references: list | None = None,
        output_path: Path | None = None,
        cfg_value: float = DEFAULT_CFG_VALUE,
        inference_timesteps: int = DEFAULT_INFERENCE_TIMESTEPS,
        seed: int | None = None,
        normalize: bool = False,
        denoise: bool = False,
        max_len: int = 4096,
    ) -> bytes:
        """Return 16-bit PCM WAV bytes; also write to disk when output_path is set."""

    def stream(self, **kwargs: Any) -> Iterator[np.ndarray]:
        """Yield float32 mono chunks. Default: one chunk containing everything."""
        audio = self.synthesize(**kwargs)
        import soundfile as sf

        samples, _sr = sf.read(io.BytesIO(audio), dtype="float32")
        yield samples.astype(np.float32)

    def supports_voice_clone(self) -> bool:
        return False

    def transcribe(self, audio_path) -> str:
        raise RuntimeError("Automatic transcription is not available with this backend")

    @property
    def sample_rate(self) -> int:
        return DEFAULT_SAMPLE_RATE

    def status(self) -> dict:
        return {"backend": self.name, "model_loaded": False, "device": None, "sample_rate": self.sample_rate}


class DummyTTSBackend(TTSBackend):
    """Deterministic sine-wave backend for development and CI."""

    name = "dummy"

    def synthesize(self, *, text, mode="auto", control=None, references=None, output_path=None, **kwargs) -> bytes:
        duration = max(1.0, min(len(text) / 15.0, 20.0))
        if references:
            duration += 0.5 * len(references)
        num_samples = int(DEFAULT_SAMPLE_RATE * duration)
        freq = 440.0
        if mode == "design":
            freq = 523.25  # C5
        elif mode == "ultimate":
            freq = 392.0  # G4
        elif references:
            freq = 349.23  # F4: cloning tone
        t = np.arange(num_samples) / DEFAULT_SAMPLE_RATE
        audio = (0.25 * np.sin(2 * math.pi * freq * t)).astype(np.float32)
        wav = float_to_wav_bytes(audio, DEFAULT_SAMPLE_RATE)
        if output_path:
            Path(output_path).write_bytes(wav)
        return wav

    def stream(self, **kwargs) -> Iterator[np.ndarray]:
        audio = self.synthesize(**kwargs)
        import soundfile as sf

        samples, _sr = sf.read(io.BytesIO(audio), dtype="float32")
        half = max(1, len(samples) // 2)
        yield samples[:half].astype(np.float32)
        yield samples[half:].astype(np.float32)

    def supports_voice_clone(self) -> bool:
        return True

    def status(self) -> dict:
        return {"backend": self.name, "model_loaded": True, "device": "n/a", "sample_rate": DEFAULT_SAMPLE_RATE}


class LocalVoxCPM2Backend(TTSBackend):
    """In-process VoxCPM2 inference through the voxcpm package.

    The model is loaded lazily on first use (loading takes a while on CPU) and
    generation is serialized with a lock, because the model is stateful and not
    thread-safe.
    """

    name = "local"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._model = None
        self._asr = None
        self._text_normalizer = None
        self._lock = threading.Lock()
        self._device: str | None = None
        self._sample_rate: int | None = None

    # -- loading ----------------------------------------------------- #

    def _resolve_optimize(self, device: str) -> bool:
        value = (self.settings.tts_optimize or "auto").strip().lower()
        if value in ("true", "1", "yes", "on"):
            return True
        if value in ("false", "0", "no", "off"):
            return False
        return device.startswith("cuda")

    def load(self):
        """Load the model if not already loaded. Thread-safe."""
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            model_name = validate_model_name(str(self.settings.tts_model_name))
            logger.info(
                "Loading VoxCPM2 from %s (device=%s) ...",
                model_name,
                self.settings.tts_device,
            )
            import voxcpm

            self._model = voxcpm.VoxCPM.from_pretrained(
                model_name,
                load_denoiser=self.settings.tts_load_denoiser,
                optimize=self._resolve_optimize(str(self.settings.tts_device)),
                device=self.settings.tts_device,
            )
            tts_model = self._model.tts_model
            self._device = getattr(tts_model, "device", None) or str(self.settings.tts_device)
            self._sample_rate = int(tts_model.sample_rate)
            if str(self._device).startswith("cpu") and int(self.settings.tts_cpu_threads) > 0:
                try:
                    import torch

                    torch.set_num_threads(int(self.settings.tts_cpu_threads))
                except Exception:
                    pass
            logger.info("VoxCPM2 loaded on %s (output sample rate: %s Hz)", self._device, self._sample_rate)
            return self._model

    # -- helpers ----------------------------------------------------- #

    @staticmethod
    def _reference(references: list | None) -> dict | None:
        if not references:
            return None
        return references[0]

    def _resolve_mode(self, mode: str, control: str | None, ref: dict | None) -> tuple:
        """Normalize mode and strip the control instruction where it does not apply."""
        mode = (mode or "auto").strip().lower()
        if mode not in VALID_MODES:
            raise ValueError("mode must be one of: auto, design, controllable, ultimate")
        has_audio = bool(ref and ref.get("audio_path"))
        has_transcript = bool(ref and (ref.get("text") or "").strip())
        if mode == "auto":
            if has_audio and has_transcript:
                mode = "ultimate"
            elif has_audio:
                mode = "controllable"
            else:
                mode = "design"
        control = (control or "").strip() or None
        if mode == "ultimate":
            control = None  # continuation cloning disables the control instruction
        if mode == "design" and has_audio:
            mode = "controllable"  # audio present: it is cloning, not design
        return mode, control

    def _build_generate_kwargs(
        self,
        text: str,
        mode: str,
        control: str | None,
        references: list | None,
        cfg_value: float,
        inference_timesteps: int,
        seed: int | None,
        normalize: bool,
        denoise: bool,
        max_len: int,
    ) -> dict:
        ref = self._reference(references)
        mode, control = self._resolve_mode(mode, control, ref)
        text = text.strip().replace(chr(10), " ")
        kwargs: dict = {"text": text}

        ref_path = ref.get("audio_path") if ref else None
        ref_text = (ref.get("text") or "").strip() if ref else ""

        if mode == "ultimate" and ref_path and ref_text:
            kwargs["prompt_wav_path"] = ref_path
            kwargs["prompt_text"] = ref_text
            kwargs["reference_wav_path"] = ref_path
        elif ref_path:
            kwargs["reference_wav_path"] = ref_path

        if control:
            # Parentheses are the model control-instruction delimiter.
            clean = re.sub(r"[()（）]", "", control).strip()
            if clean:
                kwargs["text"] = "(" + clean + ")" + kwargs["text"]

        # Strip wrapping quotes: they add nothing to the spoken output and
        # wetext's English pipeline can choke on them in some environments.
        quote_chars = ('"', "'", "“", "”", "‘", "’", "「", "」")
        while (
            len(kwargs["text"]) >= 2
            and kwargs["text"][0] in quote_chars
            and kwargs["text"][-1] in quote_chars
        ):
            kwargs["text"] = kwargs["text"][1:-1].strip()

        # Normalize here rather than inside the library: wetext raises on
        # unexpected input, and we prefer a degraded-but-working generation
        # over a dead job.
        if normalize:
            try:
                if self._text_normalizer is None:
                    from voxcpm.utils.text_normalize import TextNormalizer

                    self._text_normalizer = TextNormalizer()
                normalized = self._text_normalizer.normalize(kwargs["text"])
                if normalized.strip():
                    kwargs["text"] = normalized
                else:
                    logger.warning("Text normalization produced empty output; keeping raw text")
            except Exception as exc:
                logger.warning("Text normalization unavailable (%s); keeping raw text", exc)

        kwargs.update(
            cfg_value=cfg_value,
            inference_timesteps=inference_timesteps,
            min_len=2,
            max_len=max_len,
            normalize=False,  # already applied above (or skipped safely)
            denoise=denoise,
            retry_badcase=bool(self.settings.tts_retry_badcase),
            retry_badcase_max_times=int(self.settings.tts_retry_badcase_max_times),
            seed=seed,
        )
        logger.info("generate (mode=%s): %r", mode, kwargs["text"][:60])
        return kwargs

    # -- synthesis --------------------------------------------------- #

    def _filter_generate_kwargs(self, kwargs: dict) -> dict:
        """Drop kwargs the installed voxcpm release does not accept.

        The PyPI voxcpm 2.0.3 release predates the 'seed' parameter (the git
        checkout has it), so passing unsupported kwargs raises TypeError.
        Filter against the real _generate signature and log what was dropped.
        """
        model = self._model
        if model is None:
            return kwargs
        generate_fn = getattr(model, "_generate", None)
        if generate_fn is None:
            return kwargs
        try:
            import inspect

            params = inspect.signature(generate_fn).parameters
        except (TypeError, ValueError):
            return kwargs
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        accepted = set(params.keys())
        dropped = [k for k in kwargs if k not in accepted]
        if dropped:
            logger.warning(
                "Installed voxcpm does not accept these generation options (ignored): %s",
                ", ".join(sorted(dropped)),
            )
        return {k: v for k, v in kwargs.items() if k in accepted}

    def synthesize(
        self,
        *,
        text,
        mode="auto",
        control=None,
        references=None,
        output_path=None,
        cfg_value=DEFAULT_CFG_VALUE,
        inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
        seed=None,
        normalize=False,
        denoise=False,
        max_len=4096,
    ) -> bytes:
        model = self.load()
        kwargs = self._build_generate_kwargs(
            text, mode, control, references, cfg_value, inference_timesteps, seed, normalize, denoise, max_len
        )
        kwargs = self._filter_generate_kwargs(kwargs)
        with self._lock:
            try:
                wav = model.generate(**kwargs)
            except Exception as exc:
                # Reference enhancement depends on FFmpeg system libraries via
                # torchcodec; when they are missing, retry without denoising
                # so cloning still works (without the enhancement pass).
                if not (kwargs.get("denoise") and is_denoiser_library_error(exc)):
                    raise
                logger.warning("Reference denoising unavailable (%s); retrying without enhancement", exc)
                kwargs["denoise"] = False
                wav = model.generate(**kwargs)
        audio = float_to_wav_bytes(wav, self.sample_rate)
        if output_path:
            Path(output_path).write_bytes(audio)
        return audio

    def stream(self, **kwargs: Any) -> Iterator[np.ndarray]:
        model = self.load()
        gen_kwargs = self._build_generate_kwargs(
            kwargs.pop("text"),
            kwargs.pop("mode", "auto"),
            kwargs.pop("control", None),
            kwargs.pop("references", None),
            kwargs.pop("cfg_value", DEFAULT_CFG_VALUE),
            kwargs.pop("inference_timesteps", DEFAULT_INFERENCE_TIMESTEPS),
            kwargs.pop("seed", None),
            kwargs.pop("normalize", False),
            kwargs.pop("denoise", False),
            kwargs.pop("max_len", 4096),
        )
        gen_kwargs = self._filter_generate_kwargs(gen_kwargs)
        with self._lock:
            for chunk in model.generate_streaming(**gen_kwargs):
                yield np.asarray(chunk, dtype=np.float32).squeeze()

    def supports_voice_clone(self) -> bool:
        return True

    # -- ASR --------------------------------------------------------- #

    def transcribe(self, audio_path) -> str:
        with self._lock:
            if self._asr is None:
                from funasr import AutoModel

                device = self.settings.asr_device
                if device in (None, "", "auto"):
                    try:
                        import torch

                        device = "cuda:0" if torch.cuda.is_available() else "cpu"
                    except Exception:
                        device = "cpu"
                logger.info("Loading ASR model %s on %s ...", self.settings.asr_model, device)
                self._asr = AutoModel(
                    model=self.settings.asr_model,
                    disable_update=True,
                    log_level="ERROR",
                    device=device,
                )
            result = self._asr.generate(input=str(audio_path), language="auto", use_itn=True)
        raw = result[0]["text"]
        # SenseVoice prefixes a language tag, e.g. "<|zh|><|NEUTRAL|><|Speech|>..."
        return raw.split("|>")[-1].strip()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate or DEFAULT_SAMPLE_RATE

    def status(self) -> dict:
        return {
            "backend": self.name,
            "model_loaded": self._model is not None,
            "device": self._device,
            "sample_rate": self.sample_rate,
        }


class HTTPProxyBackend(TTSBackend):
    """Forward requests to a remote OpenAI-compatible server.

    Point it at a containerized VoxCPM2 engine (vLLM-Omni, Nano-vLLM or another
    instance of this app) running elsewhere.
    """

    name = "http"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def synthesize(
        self,
        *,
        text,
        mode="auto",
        control=None,
        references=None,
        output_path=None,
        cfg_value=DEFAULT_CFG_VALUE,
        inference_timesteps=DEFAULT_INFERENCE_TIMESTEPS,
        seed=None,
        normalize=False,
        denoise=False,
        max_len=4096,
    ) -> bytes:
        import requests

        payload: dict = {
            "input": text,
            "mode": mode,
            "control": control,
            "cfg_value": cfg_value,
            "inference_timesteps": inference_timesteps,
            "seed": seed,
            "normalize": normalize,
            "denoise": denoise,
            "max_new_tokens": max_len,
        }
        if references:
            mapped = []
            for ref in references:
                copy = dict(ref)
                copy["audio_path"] = self._to_container_path(ref.get("audio_path"))
                mapped.append(copy)
            payload["references"] = mapped
        response = requests.post(self.settings.http_tts_url, json=payload, timeout=1800)
        response.raise_for_status()
        audio = response.content
        if output_path:
            Path(output_path).write_bytes(audio)
        return audio

    def _to_container_path(self, audio_path: str | None) -> str | None:
        """Map a host uploads path to the path mounted inside the remote container."""
        if not audio_path:
            return audio_path
        try:
            host_uploads = Path(self.settings.upload_dir).resolve()
            src = Path(audio_path).resolve()
            rel = src.relative_to(host_uploads)
            return str(Path(self.settings.http_tts_uploads_path) / rel)
        except (ValueError, OSError):
            return str(Path(audio_path).resolve())

    def supports_voice_clone(self) -> bool:
        return True

    def status(self) -> dict:
        return {"backend": self.name, "model_loaded": True, "device": None, "sample_rate": DEFAULT_SAMPLE_RATE}


# --------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def validate_model_name(model_name: str) -> str:
    """Return the model path/repo id after sanity checking it.

    A missing local path would otherwise surface as a confusing
    huggingface_hub "repo id" error deep inside the library.
    """
    model_name = (model_name or "").strip()
    if not model_name:
        raise FileNotFoundError(
            "TTS_MODEL_NAME is not set — configure it with a local model directory"
            " or a Hugging Face repo id such as 'openbmb/VoxCPM2'."
        )
    if not Path(model_name).is_dir() and not re.match(
        r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?$", model_name
    ):
        raise FileNotFoundError(
            "TTS model directory not found: "
            + model_name
            + " — download the weights first (see INSTALL.md) or set TTS_MODEL_NAME"
            " to an existing local directory or a Hugging Face repo id such as"
            " 'openbmb/VoxCPM2'."
        )
    return model_name


def get_tts_backend() -> TTSBackend:
    """Return the process-wide backend instance.

    A single instance is deliberate: the local backend holds the (large) model
    and serializes generation with a lock, so every request must share it.
    """
    settings = get_settings()
    backend = settings.tts_backend.lower()
    if backend == "dummy":
        return DummyTTSBackend()
    if backend == "local":
        return LocalVoxCPM2Backend(settings)
    if backend == "http":
        return HTTPProxyBackend(settings)
    raise ValueError("Unknown TTS backend: " + backend)

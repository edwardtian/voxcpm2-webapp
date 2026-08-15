"""Unit tests for TTS backend implementations."""

import wave
from io import BytesIO

from voxcpm_tts_server.services.tts import (
    DEFAULT_SAMPLE_RATE,
    DummyTTSBackend,
    LocalVoxCPM2Backend,
)


def test_dummy_synthesize_returns_valid_wav():
    backend = DummyTTSBackend()
    audio = backend.synthesize(text="Hello world")
    with wave.open(BytesIO(audio), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == DEFAULT_SAMPLE_RATE
        assert wf.getnframes() > 0


def test_dummy_synthesize_writes_file(tmp_path):
    backend = DummyTTSBackend()
    out = tmp_path / "out.wav"
    audio = backend.synthesize(text="Hello", output_path=out)
    assert out.exists()
    assert out.read_bytes() == audio


def test_dummy_stream_yields_chunks():
    backend = DummyTTSBackend()
    chunks = list(backend.stream(text="Hello streaming world"))
    assert len(chunks) == 2
    assert all(len(c) > 0 for c in chunks)


def test_dummy_mode_and_reference():
    backend = DummyTTSBackend()
    refs = [{"audio_path": "/tmp/ref.wav", "text": "reference"}]
    audio = backend.synthesize(text="Hello", mode="controllable", references=refs)
    with wave.open(BytesIO(audio), "rb") as wf:
        assert wf.getframerate() == DEFAULT_SAMPLE_RATE
        assert wf.getnframes() > 0


def test_mode_resolution_logic():
    backend = LocalVoxCPM2Backend()
    assert backend._resolve_mode("auto", "some control", None) == ("design", "some control")
    assert backend._resolve_mode("auto", "c", {"audio_path": "x.wav", "text": ""}) == ("controllable", "c")
    assert backend._resolve_mode("auto", "c", {"audio_path": "x.wav", "text": "hello"}) == ("ultimate", None)
    assert backend._resolve_mode("ultimate", "c", {"audio_path": "x.wav", "text": "hello"}) == ("ultimate", None)


def test_build_generate_kwargs_control_wrapping():
    backend = LocalVoxCPM2Backend()
    kwargs = backend._build_generate_kwargs(
        "Hello.", "design", "A young woman, gentle voice", None,
        2.0, 10, None, False, False, 4096,
    )
    assert kwargs["text"] == "(A young woman, gentle voice)Hello."
    assert "reference_wav_path" not in kwargs
    assert "prompt_wav_path" not in kwargs


def test_missing_local_model_path_gives_clear_error():
    import pytest

    from voxcpm_tts_server.config import Settings
    from voxcpm_tts_server.services.tts import validate_model_name

    with pytest.raises(FileNotFoundError, match="TTS model directory not found"):
        validate_model_name("/workspace/models/VoxCPM2")
    with pytest.raises(FileNotFoundError, match="TTS_MODEL_NAME is not set"):
        validate_model_name("")
    backend = LocalVoxCPM2Backend(
        Settings(tts_model_name="/workspace/models/VoxCPM2", tts_backend="local")
    )
    with pytest.raises(FileNotFoundError, match="TTS model directory not found"):
        backend.load()


def test_model_name_validation_accepts_valid_values(tmp_path):
    from voxcpm_tts_server.services.tts import validate_model_name

    # Repo ids pass through unchanged (downloading happens later).
    assert validate_model_name("openbmb/VoxCPM2") == "openbmb/VoxCPM2"
    assert validate_model_name("VoxCPM2") == "VoxCPM2"
    # Existing local directories are accepted.
    assert validate_model_name(str(tmp_path)) == str(tmp_path)


class _OldVoxCPMModel:
    """Fake voxcpm without the seed parameter (PyPI 2.0.3 shape)."""

    def _generate(
        self,
        text,
        prompt_wav_path=None,
        prompt_text=None,
        reference_wav_path=None,
        cfg_value=2.0,
        inference_timesteps=10,
        min_len=2,
        max_len=4096,
        normalize=False,
        denoise=False,
        retry_badcase=True,
        retry_badcase_max_times=3,
        retry_badcase_ratio_threshold=6.0,
        streaming=False,
    ):
        return None


def test_generate_kwargs_filter_drops_unsupported_seed():
    backend = LocalVoxCPM2Backend()
    backend._model = _OldVoxCPMModel()
    kwargs = {
        "text": "hello",
        "cfg_value": 2.0,
        "inference_timesteps": 10,
        "seed": 42,  # unsupported by the old release
        "normalize": False,
        "denoise": False,
        "min_len": 2,
        "max_len": 4096,
        "retry_badcase": True,
        "retry_badcase_max_times": 3,
    }
    filtered = backend._filter_generate_kwargs(kwargs)
    assert "seed" not in filtered
    assert filtered["text"] == "hello"
    assert filtered["cfg_value"] == 2.0


def test_generate_kwargs_filter_keeps_seed_when_supported():
    class NewModel(_OldVoxCPMModel):
        def _generate(self, **kwargs):
            return None

    backend = LocalVoxCPM2Backend()
    backend._model = NewModel()
    kwargs = {"text": "hello", "seed": 42}
    assert backend._filter_generate_kwargs(kwargs) == kwargs


class _DenoiseFailModel:
    """Fake model whose denoise path raises a torchcodec/FFmpeg error."""

    def __init__(self):
        self.calls = []
        self.sample_rate = 48000

    def _generate(self, **kwargs):
        return None

    def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        if kwargs.get("denoise"):
            raise RuntimeError(
                "Audio denoising processing failed: Could not load libtorchcodec"
            )
        import numpy as np

        return np.zeros(1600, dtype=np.float32)


def test_wrapping_quotes_are_stripped_before_generation():
    backend = LocalVoxCPM2Backend()
    kwargs = backend._build_generate_kwargs(
        chr(34) + "Hi there! Here's your staff badge." + chr(34), "design", None, None,
        2.0, 10, None, False, False, 4096,
    )
    assert kwargs["text"] == "Hi there! Here's your staff badge."
    # Curly quotes are stripped too.
    kwargs = backend._build_generate_kwargs(
        "“Hello there.”", "design", None, None, 2.0, 10, None, False, False, 4096,
    )
    assert kwargs["text"] == "Hello there."


def test_normalize_true_still_works_with_quotes():
    backend = LocalVoxCPM2Backend()
    kwargs = backend._build_generate_kwargs(
        '"Hello, here is your badge."', "design", None, None,
        2.0, 10, None, True, False, 4096,
    )
    assert "badge" in kwargs["text"]
    assert kwargs["text"].startswith("Hello,")


def test_denoise_library_failure_falls_back_without_denoise(tmp_path):
    backend = LocalVoxCPM2Backend()
    fake = _DenoiseFailModel()
    backend._model = fake
    backend.load = lambda: fake

    out = backend.synthesize(text="hello", denoise=True, output_path=tmp_path / "out.wav")
    assert fake.calls[0]["denoise"] is True
    assert fake.calls[1]["denoise"] is False
    assert out.startswith(b"RIFF")
    assert (tmp_path / "out.wav").exists()


def test_denoise_failure_not_masked_for_other_errors():
    backend = LocalVoxCPM2Backend()

    class OtherErrorModel(_DenoiseFailModel):
        def generate(self, **kwargs):
            raise ValueError("some unrelated problem")

    fake = OtherErrorModel()
    backend._model = fake
    backend.load = lambda: fake

    import pytest

    with pytest.raises(ValueError, match="unrelated"):
        backend.synthesize(text="hello", denoise=True)


def test_is_denoiser_library_error_matching():
    from voxcpm_tts_server.services.tts import is_denoiser_library_error

    assert is_denoiser_library_error(RuntimeError("Audio denoising processing failed: x"))
    assert is_denoiser_library_error(RuntimeError("Could not load libtorchcodec"))
    assert is_denoiser_library_error(RuntimeError("libavutil.so.61: cannot open shared object file"))
    assert not is_denoiser_library_error(RuntimeError("CUDA out of memory"))
    assert not is_denoiser_library_error(ValueError("bad text"))

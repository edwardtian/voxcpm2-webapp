# VoxCPM2 TTS Server

A self-hosted web application and OpenAI-compatible inference API for
[OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) — a 2B tokenizer-free TTS
model with **30 languages**, **Voice Design**, **Controllable Voice Cloning**,
**Ultimate Cloning**, and **48 kHz** studio-quality output.

> License: both the VoxCPM2 model weights and this application are released
> under the Apache-2.0 license.

## Features

- **Three VoxCPM2 generation modes**
  - 🎨 *Voice Design* — create a brand-new voice from a natural-language description
  - 🎛️ *Controllable Cloning* — clone timbre from reference audio, steer emotion/pace/style
  - 🎙️ *Ultimate Cloning* — reference audio + transcript, audio-continuation cloning
- **Inference API**
  - OpenAI-compatible `POST /v1/audio/speech`
  - API-key authentication (`X-API-Key` or `Authorization: Bearer`)
  - WAV response or SSE streaming (pcm16 chunks)
  - `GET /health` with backend / model status
- **Web UI**
  - Background generation queue with a live progress page (no more stuck requests)
  - User registration / login / password change
  - Dashboard, TTS studio page, voice clone upload with reference transcript
  - Browser microphone recording for reference clips
  - SenseVoice auto-transcription of reference audio (one click)
  - Voice management (list, play, delete)
  - Generation history with audio playback, download, and text/CSV/ZIP export
  - Admin user management and self-registration toggle
  - API-key creation and revocation
- **Pluggable TTS backends**
  - `local` — in-process VoxCPM2 inference via the `voxcpm` package (default)
  - `dummy` — deterministic sine-wave backend for development and CI
  - `http` — proxy to a remote OpenAI-compatible engine (vLLM-Omni, Nano-vLLM, or another instance of this app)
- **Containerized deployment** — Podman Containerfile + scripts with NVIDIA GPU support
- **Test suite** — 41 unit and smoke tests run without a GPU

## Quick start

See [INSTALL.md](INSTALL.md) for the full guide. The short version:

```bash
# 1. Install (Python 3.11 recommended)
uv venv --python 3.11 .venv
.venv/bin/uv pip install --python .venv/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cpu
.venv/bin/uv pip install --python .venv/bin/python -e ".[dev,inference]"

# 2. Download the model weights (~4.7 GB)
uvx --from huggingface-hub hf download openbmb/VoxCPM2 --local-dir models/openbmb/VoxCPM2

# 3. Configure
cp .env.example .env

# 4. Run
.venv/bin/uvicorn voxcpm_tts_server.main:app --host 0.0.0.0 --port 8808
```

Then open **http://localhost:8808**, log in with the seeded admin account, and
create voices or synthesize speech.

### Podman (GPU host)

```bash
./scripts/build-podman.sh
./scripts/start-podman.sh
```

The container image is built on `python:3.11-slim` with the PyTorch stack
(torch 2.11 + torchcodec 0.16, CUDA 13.0) installed from the official PyTorch
index — including Blackwell (sm_120) GPU kernels — and runs the same
application with the local VoxCPM2 backend and GPU access via
`--device nvidia.com/gpu=all` (NVIDIA Container Toolkit CDI).

## API examples

Voice design:

```bash
curl -X POST http://localhost:8808/v1/audio/speech \
  -H "X-API-Key: your-key" \
  -H "Content-Type: application/json" \
  -d '{"input":"Hello from VoxCPM2!","mode":"design","control":"A warm young woman, gentle voice"}' \
  --output design.wav
```

Ultimate cloning with a reference clip:

```bash
curl -X POST http://localhost:8808/v1/audio/speech \
  -H "X-API-Key: your-key" \
  -H "Content-Type: application/json" \
  -d '{"input":"And now the cloned voice speaks.","mode":"ultimate","references":[{"audio_path":"/path/to/ref.wav","text":"What the reference says"}]}' \
  --output clone.wav
```

Streaming (SSE, base64 pcm16 chunks):

```bash
curl -N -X POST http://localhost:8808/v1/audio/speech \
  -H "X-API-Key: your-key" \
  -H "Content-Type: application/json" \
  -d '{"input":"Stream me","stream":true}'
```

### Request fields

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `input` | string | required | Text to speak (max 4000 chars) |
| `voice` | string | `default` | Saved voice id, or `default` |
| `mode` | string | `auto` | `design` \| `controllable` \| `ultimate` \| `auto` |
| `control` | string | — | Natural-language control instruction (Chinese & English) |
| `references` | list | — | `[{audio_path, text}]` reference clips for cloning |
| `cfg_value` | float | 2.0 | Guidance scale |
| `inference_timesteps` | int | 10 | LocDiT flow-matching steps |
| `seed` | int | random | Reproducibility seed |
| `normalize` | bool | false | wetext text normalization |
| `denoise` | bool | false | ZipEnhancer reference denoising |
| `max_new_tokens` | int | 4096 | Generation length cap |
| `stream` | bool | false | SSE pcm16 streaming response |
| `response_format` | string | `wav` | Output format (wav) |

## Project layout

```
.
├── voxcpm_tts_server/      # FastAPI backend
│   ├── config.py           # pydantic-settings
│   ├── database.py         # SQLAlchemy models
│   ├── auth.py             # password / API-key hashing
│   ├── dependencies.py     # auth + DB dependencies
│   ├── schemas.py          # request/response models
│   ├── services/tts.py     # local / dummy / http TTS backends + ASR
│   ├── routes/             # REST + OpenAI-compatible routers
│   ├── web.py              # browser-facing HTML routes
│   └── main.py             # app factory and lifespan
├── templates/              # Jinja2 HTML pages
├── static/                 # CSS and JS
├── tests/                  # pytest suite (runs without a GPU)
├── scripts/                # native + podman start scripts
├── Containerfile           # CUDA container image
└── pyproject.toml
```

## Credits

- [VoxCPM / VoxCPM2](https://github.com/OpenBMB/VoxCPM) by OpenBMB — Apache-2.0
- SenseVoiceSmall (FunASR) for reference transcription
- ZipEnhancer for reference audio denoising

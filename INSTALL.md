# INSTALL.md — VoxCPM2 TTS Server

This guide covers installing and running the server on your own hardware,
natively or in a Podman container.

## Requirements

- Python 3.10–3.12 (3.11 recommended; the `voxcpm` package does not support 3.13 yet)
- `git`, `curl`, and a C compiler for some Python packages
- For real-time inference: an NVIDIA GPU with ≥ 8 GB VRAM (RTX 4090 class gives RTF ≈ 0.3)
- CPU-only works too, but a 2B diffusion-AR model is slow on CPU (minutes per sentence)
- ~5 GB disk for the model weights, ~6 GB for the Python environment

## 1. Clone and create a virtual environment

```bash
git clone <your-repo-url> voxcpm2-tts-server
cd voxcpm2-tts-server

uv venv --python 3.11 .venv
.venv/bin/uv pip install --python .venv/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cpu
# voxcpm from the bundled checkout (the PyPI 2.0.3 release predates the seed option)
SETUPTOOLS_SCM_PRETEND_VERSION=2.0.3 .venv/bin/uv pip install --python .venv/bin/python ./voxcpm_repo
.venv/bin/uv pip install --python .venv/bin/python -e ".[dev,inference]"
```

On a GPU host, install CUDA-enabled PyTorch instead (omit the CPU index):

```bash
.venv/bin/uv pip install --python .venv/bin/python torch torchaudio
```

## 2. Download the model weights

```bash
uvx --from huggingface-hub hf download openbmb/VoxCPM2 --local-dir models/openbmb/VoxCPM2
```

The weights (~4.7 GB) end up in `models/openbmb/VoxCPM2`. On first inference the
app also downloads the ZipEnhancer denoiser from ModelScope and the SenseVoice
ASR model; both are cached under `.cache/` inside the project.

## 3. Configure

```bash
cp .env.example .env
```

At minimum set:

```bash
SECRET_KEY="a-long-random-string"
ADMIN_EMAIL="admin@example.com"
ADMIN_PASSWORD="a-strong-admin-password"
```

Key settings:

| Variable | Default | Description |
| --- | --- | --- |
| `TTS_BACKEND` | `local` | `local` \| `dummy` \| `http` |
| `TTS_MODEL_NAME` | `./models/openbmb/VoxCPM2` | Local path or HF repo id |
| `TTS_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` \| `cuda:N` \| `mps` |
| `TTS_LOAD_DENOISER` | `true` | Load the ZipEnhancer denoiser |
| `TTS_OPTIMIZE` | `auto` | torch.compile; auto = only on CUDA |
| `HTTP_TTS_URL` | — | Remote engine URL for the `http` backend |
| `ASR_MODEL` | `iic/SenseVoiceSmall` | ModelScope ASR model for transcribe |
| `PORT` | `8808` | Listen port |

## 4. Run

```bash
# Dummy backend (fast, no model, good for trying the UI)
TTS_BACKEND=dummy .venv/bin/uvicorn voxcpm_tts_server.main:app --port 8808

# Real VoxCPM2 backend
.venv/bin/uvicorn voxcpm_tts_server.main:app --host 0.0.0.0 --port 8808
```

or with the helper script:

```bash
./scripts/start_server.sh
```

Open **http://localhost:8808**. The first synthesis request loads the model,
which can take a few minutes on CPU; watch the server log for progress.

## 5. Tests

```bash
.venv/bin/python -m pytest tests -v
```

Tests use the `dummy` backend and an in-memory SQLite database — no GPU needed.

## Podman deployment (GPU host)

Prerequisites: `podman`, the NVIDIA Container Toolkit with CDI
(`nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`), and the model
weights downloaded to `models/openbmb/VoxCPM2`.

```bash
./scripts/build-podman.sh     # builds localhost/voxcpm2-tts-server:latest
./scripts/start-podman.sh     # starts the container with GPU access
podman logs -f voxcpm2-tts
```

All models are available offline at serving time:

- The VoxCPM2 weights are mounted read-only from `./models` (host).
- The ZipEnhancer denoiser and the SenseVoice ASR model are **downloaded
  during the image build** (baked into the image) and seeded into the
  mounted cache directory `./cache` on the container's first start. Later
  restarts reuse the persistent cache, so nothing is fetched while serving.

The container mounts `./models` (read-only), `./uploads`, `./data`, and
`./cache`. Use `PORT=8080 ./scripts/start-podman.sh` to change the host
port, and `--gpus all` instead of the CDI device spec if your podman
supports it (see the comments in the script).

The container mounts `./models` (read-only), `./uploads`, and `./data` and
listens on port 8808. Use `PORT=8080 ./scripts/start-podman.sh` to change the
host port, and `--gpus all` instead of the CDI device spec if your podman
supports it (see the comments in the script).

The image installs torch 2.11 + torchcodec 0.16 (CUDA 13.0, `cu130`) from the
official PyTorch index, which includes Blackwell (sm_120) GPU kernels; the
host NVIDIA driver must be >= 580. On pre-Blackwell GPUs you may rebuild with
`podman build --build-arg CUDA_TAG=cu126 ...` (driver >= 560).


### Running behind a remote engine (http backend)

If you serve VoxCPM2 with vLLM-Omni or Nano-vLLM elsewhere, point the web app
at it:

```bash
TTS_BACKEND=http \
HTTP_TTS_URL=http://gpu-host:8000/v1/audio/speech \
HTTP_TTS_UPLOADS_PATH=/workspace/uploads \
.venv/bin/uvicorn voxcpm_tts_server.main:app --port 8808
```

Reference audio paths stored under the uploads directory are remapped to
`HTTP_TTS_UPLOADS_PATH` when forwarded to the engine.

## Generation queue

VoxCPM2 is stateful and generates one request at a time, and CPU inference
can take minutes. To keep the UI and API responsive:

- Web TTS submissions return immediately and redirect to a live progress page
  (/tts/jobs/<id>), which polls the queue status and jumps to the finished
  audio.
- The synchronous /v1/audio/speech endpoint waits on the queue; when more
  than TTS_QUEUE_MAXSIZE (default 8) jobs are waiting it answers 503 instead
  of piling up, and it gives up after TTS_API_TIMEOUT seconds (default 3600).
- TTS_RETRY_BADCASE / TTS_RETRY_BADCASE_MAX_TIMES control the model's
  badcase re-runs, which re-generate the whole audio and multiply CPU time —
  consider disabling them on CPU hosts.
- TTS_CPU_THREADS caps torch threads so long CPU generations do not starve
  the web server.

## Troubleshooting

- **"Could not load libtorchcodec ... libavutil.so.XX: cannot open shared
  object file" (container, when cloning with reference enhancement)** —
  torchcodec's audio decoder links against system FFmpeg libraries, which the
  slim image did not ship. The updated Containerfile installs `ffmpeg`;
  rebuild the image. Until then, unchecking "Reference audio enhancement" on
  the TTS page skips the denoising pass (cloning still works). The app also
  now retries automatically without enhancement when denoising is broken.
- **"VoxCPM._generate() got an unexpected keyword argument 'seed'"** — the
  installed voxcpm is the PyPI 2.0.3 release, which predates the seed
  parameter that the git checkout (and this app) supports. Install from the
  bundled checkout (`pip install ./voxcpm_repo`) or rebuild the image with
  the updated Containerfile, which pins the checkout. The app also filters
  unsupported generation options with a warning, so older releases still
  work (with random seeds).
- **"CUDA error: no kernel image is available for execution on the device"** —
  the PyTorch build in the image has no kernels for your GPU's compute
  capability. On Blackwell GPUs (sm_120, e.g. RTX PRO 6000 / RTX 5090) only
  PyTorch's CUDA 12.8+ builds contain the kernels — rebuild with the
  cu130-based Containerfile:

      ./scripts/build-podman.sh
      ./scripts/start-podman.sh

  (or without syncing files:
  `podman build --build-arg CUDA_TAG=cu130 -t localhost/voxcpm2-tts-server:latest -f Containerfile .`)
  Verify inside the container:
  `podman exec voxcpm2-tts python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability())"`
  — it should print `True (12, 0)` with no sm_120 warning. Requires driver >= 580.
- **"Repo id must be in the form 'repo_name' or 'namespace/repo_name'"** —
  TTS_MODEL_NAME points at a directory that does not exist inside the
  container, so the voxcpm library tries to interpret it as a Hugging Face
  repo id. The start script mounts the host models directory at
  /workspace/models, so weights downloaded to models/openbmb/VoxCPM2 must be
  referenced as /workspace/models/openbmb/VoxCPM2 inside the container.
  Use the updated scripts/start-podman.sh (it auto-detects the path), or set
  TTS_MODEL_NAME=/workspace/models/openbmb/VoxCPM2 explicitly. Since
  start-podman.sh passes TTS_MODEL_NAME as an environment variable, no image
  rebuild is needed.
- **"Could not load this library: .../libtorchcodec_image.so" when denoising** —
  the torchcodec wheel from PyPI is built against CUDA PyTorch. If you run
  CPU-only PyTorch, install the matching CPU build:

      .venv/bin/uv pip install --python .venv/bin/python --reinstall torchcodec --index-url https://download.pytorch.org/whl/cpu

  (the CUDA-based container image ships matching CUDA builds already)

- **Slow first request** — the model loads lazily; preload by hitting
  `/v1/audio/speech` once or by sending a short text.
- **CUDA out of memory** — VoxCPM2 needs ~8 GB VRAM; stop other GPU jobs or set
  `TTS_DEVICE=cpu`.
- **Transcribe returns 503** — SenseVoice only works with the `local` backend;
  the dummy and http backends do not ship an ASR model.
- **Sandboxed/containerized environments without GPU passthrough** — run with
  `TTS_BACKEND=dummy` for UI development, or use the http backend against a
  remote GPU engine.

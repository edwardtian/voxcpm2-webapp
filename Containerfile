# VoxCPM2 TTS server container image (CUDA).
#
# Build on a GPU host:
#   podman build -t voxcpm2-tts-server -f Containerfile .
#
# Run with GPU access (NVIDIA Container Toolkit / CDI):
#   podman run --rm --device nvidia.com/gpu=all -p 8808:8808 \
#     -v ./models:/workspace/models:ro -v ./uploads:/workspace/uploads \
#     -v ./data:/workspace/data -v ./cache:/workspace/.cache voxcpm2-tts-server
#
# The PyTorch stack is installed from a single CUDA index so torch, torchaudio
# and torchcodec builds stay consistent. torch 2.11 is the newest release whose
# torchaudio ships CUDA wheels. Blackwell (sm_120) kernels are only compiled
# into PyTorch's CUDA 12.8+ builds, so the default is cu130 — cu126 builds
# (max sm_90) produce "CUDA error: no kernel image is available" on Blackwell
# GPUs, as does the old torch 2.5 image.
#
# Requirements: NVIDIA driver >= 580 (for CUDA 13.0). On pre-Blackwell GPUs
# you may use CUDA_TAG=cu126 with a driver >= 560.

FROM python:3.11-slim-bookworm

# ffmpeg ships the shared libav* libraries that torchcodec's audio decoder
# links against (needed by the ZipEnhancer reference-denoising path).
RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates libgomp1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/hf \
    MODELSCOPE_CACHE=/workspace/.cache/modelscope \
    MODELSCOPE_HOME=/workspace/.cache/modelscope-home \
    TTS_BACKEND=local \
    TTS_MODEL_NAME=/workspace/models/openbmb/VoxCPM2 \
    TTS_DEVICE=auto \
    UPLOAD_DIR=/workspace/uploads \
    DATABASE_URL=sqlite:////workspace/data/voxcpm2_tts.db

WORKDIR /workspace

ARG TORCH_VERSION=2.11.0
ARG TORCHCODEC_VERSION=0.16.0
ARG CUDA_TAG=cu130
RUN pip install --no-cache-dir \
      torch==${TORCH_VERSION} \
      torchaudio==${TORCH_VERSION} \
      torchcodec==${TORCHCODEC_VERSION} \
      --index-url https://download.pytorch.org/whl/${CUDA_TAG}

# Install voxcpm from the pinned local checkout instead of PyPI: the 2.0.3
# PyPI release predates the seed parameter that this application uses (and
# that the git checkout includes). The checkout lives in the build context.
COPY voxcpm_repo ./voxcpm_repo
ENV SETUPTOOLS_SCM_PRETEND_VERSION=2.0.3
RUN pip install --no-cache-dir ./voxcpm_repo

# Application code (the model weights are mounted at /workspace/models).
COPY pyproject.toml README.md ./
COPY voxcpm_tts_server ./voxcpm_tts_server
COPY templates ./templates
COPY static ./static
COPY tests ./tests

# Install this application (PyPI index); the installed voxcpm satisfies its
# dependency, so pip keeps the pinned checkout.
RUN pip install --no-cache-dir -e ".[inference]"

# Bake the runtime-downloaded models (ZipEnhancer denoiser + SenseVoice ASR)
# into the image during the build, so nothing is fetched while serving. The
# entrypoint seeds the mounted cache from this copy on first run.
RUN python -c "from modelscope import snapshot_download; snapshot_download('iic/speech_zipenhancer_ans_multiloss_16k_base', cache_dir='/opt/modelscope-baked'); snapshot_download('iic/SenseVoiceSmall', cache_dir='/opt/modelscope-baked')"

COPY scripts/container-entrypoint.sh /usr/local/bin/container-entrypoint.sh
RUN chmod +x /usr/local/bin/container-entrypoint.sh

EXPOSE 8808

ENTRYPOINT ["/usr/local/bin/container-entrypoint.sh"]
CMD ["uvicorn", "voxcpm_tts_server.main:app", "--host", "0.0.0.0", "--port", "8808"]

#!/bin/bash
# Start the VoxCPM2 TTS server in a Podman container with GPU access.
#
# Requirements on the host:
#   - podman
#   - NVIDIA Container Toolkit with CDI generation enabled
#     (nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml)
#   - the model weights under ./models/openbmb/VoxCPM2
#   - the image built with scripts/build-podman.sh
set -euo pipefail

IMAGE="localhost/voxcpm2-tts-server:latest"
CONTAINER_NAME="voxcpm2-tts"
PORT="${PORT:-8808}"
HOST="${HOST:-0.0.0.0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"

MODELS_DIR="${PROJECT_ROOT}/models"
UPLOADS_DIR="${PROJECT_ROOT}/uploads"
DATA_DIR="${PROJECT_ROOT}/data"
# Persistent cache for the models baked into the image (ZipEnhancer,
# SenseVoice). Seeded automatically on first container start.
CACHE_DIR="${PROJECT_ROOT}/cache"

if ! command -v podman &>/dev/null; then
  echo "Error: podman is not installed or not in PATH" >&2
  exit 1
fi

if ! podman image exists "${IMAGE}"; then
  echo "Error: Podman image not found: ${IMAGE}" >&2
  echo "Build it first: ${SCRIPT_DIR}/build-podman.sh" >&2
  exit 1
fi

mkdir -p "${UPLOADS_DIR}" "${DATA_DIR}" "${CACHE_DIR}"

# Resolve the in-container model path from the host-side layout. The whole
# models directory is mounted at /workspace/models, so a host path of
# models/openbmb/VoxCPM2 maps to /workspace/models/openbmb/VoxCPM2.
if [[ -n "${TTS_MODEL_NAME:-}" ]]; then
  CONTAINER_MODEL="${TTS_MODEL_NAME}"
elif [[ -d "${MODELS_DIR}/openbmb/VoxCPM2" ]]; then
  CONTAINER_MODEL="/workspace/models/openbmb/VoxCPM2"
elif [[ -d "${MODELS_DIR}/VoxCPM2" ]]; then
  CONTAINER_MODEL="/workspace/models/VoxCPM2"
else
  echo "Error: VoxCPM2 weights not found under ${MODELS_DIR}." >&2
  echo "Download them first (see INSTALL.md):" >&2
  echo "  hf download openbmb/VoxCPM2 --local-dir ${MODELS_DIR}/openbmb/VoxCPM2" >&2
  exit 1
fi
echo "Model inside container: ${CONTAINER_MODEL}"

# Remove a previously stopped container with the same name, if any.
if podman ps -a --format "{{.Names}}" | grep -qx "${CONTAINER_NAME}"; then
  echo "Removing existing container ${CONTAINER_NAME} ..."
  podman rm -f "${CONTAINER_NAME}" >/dev/null
fi

# GPU access. The canonical form for the NVIDIA Container Toolkit on Podman is
# the CDI device spec below. If your podman supports --gpus, swap the line.
PODMAN_GPU_ARGS=(--device nvidia.com/gpu=all)
# PODMAN_GPU_ARGS=(--gpus all)

# If you hit SELinux permission issues with the mounts, add:
#   --security-opt label=disable

echo "Starting container ${CONTAINER_NAME} on ${HOST}:${PORT} ..."
podman run -d \
  --name "${CONTAINER_NAME}" \
  --rm \
  --shm-size 16g \
  -p "${HOST}:${PORT}:8808" \
  "${PODMAN_GPU_ARGS[@]}" \
  -e TTS_BACKEND=local \
  -e TTS_MODEL_NAME="${CONTAINER_MODEL}" \
  -e TTS_DEVICE=auto \
  -e TTS_RETRY_BADCASE="${TTS_RETRY_BADCASE:-true}" \
  -e UPLOAD_DIR=/workspace/uploads \
  -e DATABASE_URL=sqlite:////workspace/data/voxcpm2_tts.db \
  -e ADMIN_EMAIL="${ADMIN_EMAIL:-}" \
  -e ADMIN_PASSWORD="${ADMIN_PASSWORD:-}" \
  -e SECRET_KEY="${SECRET_KEY:-change-me-in-production}" \
  -v "${MODELS_DIR}:/workspace/models:ro" \
  -v "${UPLOADS_DIR}:/workspace/uploads" \
  -v "${DATA_DIR}:/workspace/data" \
  -v "${CACHE_DIR}:/workspace/.cache" \
  "${IMAGE}"

echo "Container started. Logs:"
echo "  podman logs -f ${CONTAINER_NAME}"
echo ""
echo "Web UI:      http://localhost:${PORT}"
echo "Health:      curl http://localhost:${PORT}/health"

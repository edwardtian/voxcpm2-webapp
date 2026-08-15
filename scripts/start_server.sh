#!/bin/bash
# Start the VoxCPM2 TTS server natively (outside a container).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"

cd "${PROJECT_ROOT}"

if [[ ! -x ".venv/bin/uvicorn" ]]; then
  echo "Error: virtualenv not found at .venv — run INSTALL.md steps first." >&2
  exit 1
fi

export HF_HOME="${PROJECT_ROOT}/.cache/hf"
export MODELSCOPE_CACHE="${PROJECT_ROOT}/.cache/modelscope"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8808}"

echo "Starting VoxCPM2 TTS Server on ${HOST}:${PORT} (backend: ${TTS_BACKEND:-local})"
exec .venv/bin/uvicorn voxcpm_tts_server.main:app --host "${HOST}" --port "${PORT}"

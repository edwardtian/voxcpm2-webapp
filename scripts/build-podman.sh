#!/bin/bash
# Build the VoxCPM2 TTS server container image with Podman.
set -euo pipefail

IMAGE="localhost/voxcpm2-tts-server:latest"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd -P)"

if ! command -v podman &>/dev/null; then
  echo "Error: podman is not installed or not in PATH" >&2
  exit 1
fi

echo "Building ${IMAGE} ..."
podman build -t "${IMAGE}" -f "${PROJECT_ROOT}/Containerfile" "${PROJECT_ROOT}"

echo "Done. Image: ${IMAGE}"

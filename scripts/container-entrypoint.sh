#!/bin/bash
# Seed the mounted model cache from the copy baked into the image, so no
# model is downloaded while the server is running. The cache directory
# (/workspace/.cache) is mounted from the host and persists across restarts;
# this script only fills it on the very first run.
set -euo pipefail

MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/workspace/.cache/modelscope}"
BAKED="/opt/modelscope-baked"

if [[ -d "${BAKED}/models" ]]; then
  mkdir -p "${MODELSCOPE_CACHE}/models"
  for model_dir in "${BAKED}"/models/*; do
    [[ -d "${model_dir}" ]] || continue
    name="$(basename "${model_dir}")"
    dest="${MODELSCOPE_CACHE}/models/${name}"
    if [[ ! -d "${dest}" ]]; then
      echo "[entrypoint] seeding model cache: ${name}"
      cp -a "${model_dir}" "${dest}"
    fi
  done
fi

echo "[entrypoint] model cache ready at ${MODELSCOPE_CACHE}"
exec "$@"

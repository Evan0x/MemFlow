#!/bin/sh
set -eu

if [ -n "${MEMFLOW_DOWNLOAD_MODEL_IDS:-}" ]; then
  python -m memflow.api.model_download
fi

exec uvicorn memflow.api.app:app \
  --host 0.0.0.0 \
  --port "${PORT:-7860}" \
  --workers 1 \
  --timeout-graceful-shutdown "${MEMFLOW_SHUTDOWN_TIMEOUT_SECONDS:-30}"

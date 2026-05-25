#!/usr/bin/env bash
# Zero-manual-step Docker entrypoint: ensure samples, env, then start service.
set -euo pipefail

export PYTHONPATH="/app:${PYTHONPATH:-}"
cd /app

echo "[entrypoint] Document Intelligence Pipeline starting..."

# Load .env if present (docker-compose also injects env vars)
if [ -f /app/.env ]; then
  set -a
  # shellcheck disable=SC1091
  source /app/.env
  set +a
fi

# Download sample PDFs when missing (idempotent)
if [ -z "$(find /app/data/samples -maxdepth 1 -name '*.pdf' 2>/dev/null | head -1)" ]; then
  echo "[entrypoint] Downloading sample PDFs..."
  /app/scripts/download_samples.sh || echo "[entrypoint] Warning: sample download failed (offline?)"
fi

# Ensure output directories exist
mkdir -p /app/data/outputs /app/mlflow_tracking /app/data/annotations

echo "[entrypoint] Sample PDFs:"
ls -lh /app/data/samples/*.pdf 2>/dev/null || echo "  (none — API will still accept uploads)"

echo "[entrypoint] Launching: $*"
exec "$@"

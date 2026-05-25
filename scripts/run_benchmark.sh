#!/usr/bin/env bash
# Run benchmark inside Docker or locally.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  exec make benchmark
fi
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
python -m experiments.benchmark "$@"

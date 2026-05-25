#!/usr/bin/env bash
# Run the API locally (no Docker).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

if ! python -c "import fastapi" 2>/dev/null; then
  echo "Installing dependencies (first time may take several minutes)..."
  pip install --upgrade pip
  pip install -r requirements.txt
fi

echo ""
echo "Starting API at http://localhost:8000"
echo "Docs:  http://localhost:8000/docs"
echo ""
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

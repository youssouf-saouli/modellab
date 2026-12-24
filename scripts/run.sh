#!/usr/bin/env bash
# ModelLab - launcher for macOS / Linux
#   scripts/run.sh            -> the website on http://localhost:8000 (nothing to install)
#   scripts/run.sh notebooks  -> Jupyter (installs about 3 GB the first time)
#   scripts/run.sh api        -> the optional API, docs on http://localhost:8000/docs
set -e
cd "$(dirname "$0")/.."
PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then echo "[ERROR] Python 3 is not installed: https://www.python.org/downloads/"; exit 1; fi
if [ -z "$1" ]; then exec "$PY" tools/serve.py; fi
if [ "$1" = "notebooks" ]; then REQ=notebooks/requirements.txt; elif [ "$1" = "api" ]; then REQ=api/requirements.txt; else echo "Usage: scripts/run.sh [notebooks|api]"; exit 1; fi
if [ ! -x .venv/bin/python ]; then echo "[1/3] Creating a virtual environment (.venv)"; "$PY" -m venv .venv; fi
echo "[2/3] Installing the libraries (the first run takes a few minutes)"
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r "$REQ"
echo "[3/3] Starting (Ctrl+C to stop)"
if [ "$1" = "notebooks" ]; then exec .venv/bin/python -m notebook notebooks; fi
exec .venv/bin/python -m uvicorn api.main:app --port 8000

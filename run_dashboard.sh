#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "🌿 Starting PhytoGuard AI FastAPI Dashboard on http://127.0.0.1:8000 ..."
exec .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000

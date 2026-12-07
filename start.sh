#!/usr/bin/env bash
# Render start command: FastAPI in the background + Streamlit on $PORT.
set -euo pipefail

PORT="${PORT:-8501}"
API_PORT="${DDOS_API_PORT:-8000}"
export DDOS_API_PORT="$API_PORT"
export DDOS_API_URL="http://127.0.0.1:${API_PORT}/api"
export PYTHONUNBUFFERED=1

uvicorn app.main:app --host 127.0.0.1 --port "$API_PORT" --workers 1 &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT

python - <<'PY'
import os
import time
import urllib.request

port = os.getenv("DDOS_API_PORT", "8000")
url = f"http://127.0.0.1:{port}/api/health"
for _ in range(120):
    try:
        with urllib.request.urlopen(url, timeout=1):
            print("FastAPI ready.")
            break
    except Exception:
        time.sleep(0.5)
else:
    print("API did not report ready in 60s; starting the UI anyway.")
PY

streamlit run frontend/streamlit_app.py \
  --server.address 0.0.0.0 \
  --server.port "$PORT" \
  --server.headless true \
  --server.fileWatcherType none \
  --browser.gatherUsageStats false

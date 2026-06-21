#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"
PYTHON="${PYTHON:-python}"
PORT_SEARCH_LIMIT="${PORT_SEARCH_LIMIT:-20}"

export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

if ! "$PYTHON" - <<'PY' >/dev/null 2>&1
import gradio
PY
then
  echo "Missing gradio. Install dependencies first:"
  echo "  $PYTHON -m pip install -r requirements-mlx.txt"
  exit 1
fi

is_port_busy() {
  "$PYTHON" - "$HOST" "$1" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(0.2)
    sys.exit(0 if sock.connect_ex((host, port)) == 0 else 1)
PY
}

START_PORT="$PORT"
for _ in $(seq 1 "$PORT_SEARCH_LIMIT"); do
  if ! is_port_busy "$PORT"; then
    break
  fi
  echo "Port ${PORT} is busy; trying $((PORT + 1))"
  PORT=$((PORT + 1))
done

if is_port_busy "$PORT"; then
  echo "No free port found from ${START_PORT} to ${PORT}."
  exit 1
fi

echo "Starting Ming-omni-tts MLX WebUI at http://${HOST}:${PORT}"
exec "$PYTHON" app.py --server-name "$HOST" --server-port "$PORT" "$@"

#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_ADDRESS="${HOST_ADDRESS:-127.0.0.1}"
PORT="${PORT:-7860}"
BUNDLE_PATH="${BUNDLE_PATH:-outputs/academic_map_bundle.json}"
PYTHON="$ROOT/.venv-v2/bin/python"
PID_FILE="$ROOT/.academicmap-v2-$PORT.pid"
LOG_FILE="$ROOT/.academicmap-v2-$PORT.log"
[[ -x "$PYTHON" ]] || { echo "Missing .venv-v2. Run: python3 -m venv .venv-v2 && .venv-v2/bin/python -m pip install -r AcademicMap/requirements.txt" >&2; exit 1; }
"$PYTHON" -c 'import flask, yaml, igraph, leidenalg'
[[ ! -f "$PID_FILE" ]] || { echo "PID file already exists: $PID_FILE" >&2; exit 1; }
if command -v lsof >/dev/null && lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null; then echo "Port $PORT is already in use." >&2; exit 1; fi
cd "$ROOT/AcademicMap"
nohup "$PYTHON" -m src.web_app --host "$HOST_ADDRESS" --port "$PORT" --bundle-path "$BUNDLE_PATH" --project-root "$ROOT" >"$LOG_FILE" 2>&1 &
pid=$!
printf '%s\n' "$pid" > "$PID_FILE"
for _ in $(seq 1 30); do
  kill -0 "$pid" 2>/dev/null || { rm -f "$PID_FILE"; echo "AcademicMap V2 exited; see $LOG_FILE" >&2; exit 1; }
  if curl --fail --silent "http://$HOST_ADDRESS:$PORT/api/results" >/dev/null; then echo "ACADEMICMAP_V2_URL=http://$HOST_ADDRESS:$PORT"; exit 0; fi
  sleep 1
done
kill "$pid" 2>/dev/null || true
rm -f "$PID_FILE"
echo "AcademicMap V2 did not become ready; see $LOG_FILE" >&2
exit 1

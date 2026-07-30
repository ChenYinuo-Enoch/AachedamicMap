#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-7860}"
PID_FILE="$ROOT/.academicmap-v2-$PORT.pid"
[[ -f "$PID_FILE" ]] || { echo "AcademicMap V2 is not running on port $PORT."; exit 0; }
pid="$(tr -d '[:space:]' < "$PID_FILE")"
cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
[[ "$cmd" == *"src.web_app"* && "$cmd" == *"--port $PORT"* && "$cmd" == *"$ROOT"* ]] || { echo "PID $pid does not match this V2 web process; refusing to stop it." >&2; exit 1; }
kill "$pid"
rm -f "$PID_FILE"
echo "ACADEMICMAP_V2_STOPPED_PID=$pid"

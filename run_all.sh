#!/usr/bin/env bash
set -euo pipefail

# End-to-end local runner with checkpoint resume under logging/ and live localhost dashboard:
#   1) Dry-run parse input_story.txt (or optional story file) for free before calling Gemini.
#      If parsing fails, exit immediately without starting the dashboard or calling APIs.
#   2) Inspect checkpoint & existing story assets under logging/ so incomplete scenes/images
#      resume automatically from where the previous run left off (use --fresh to start over).
#   3) Launch local FastAPI dashboard on http://localhost:${DASHBOARD_PORT:-8000}/dashboard.
#   4) Run StoryNarrator (parallel audio & image generation), logging output to logging/<story>_run.log.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${RUN_ALL_ROOT_DIR:-$SCRIPT_DIR}"
LOGGING_DIR="${LOGGING_DIR:-$ROOT_DIR/logging}"
DASHBOARD_PORT="${DASHBOARD_PORT:-8000}"
DASHBOARD_LOG="${DASHBOARD_LOG:-$LOGGING_DIR/dashboard_server.log}"
NO_DASHBOARD="${NO_DASHBOARD:-0}"
OPEN_BROWSER="${OPEN_BROWSER:-1}"
DASHBOARD_WAIT="${DASHBOARD_WAIT:-1}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON="$PYTHON_BIN"
elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/.venv/bin/python"
else
  PYTHON="python3"
fi

mkdir -p "$LOGGING_DIR"

DASHBOARD_PID=""
cleanup_server() {
  if [[ -n "$DASHBOARD_PID" ]] && kill -0 "$DASHBOARD_PID" 2>/dev/null; then
    kill "$DASHBOARD_PID" 2>/dev/null || true
    wait "$DASHBOARD_PID" 2>/dev/null || true
  fi
}
trap cleanup_server EXIT INT TERM

# Detect optional positional story file as first argument (if it does not start with '-')
STORY_FILE=""
if [[ $# -gt 0 && "$1" != -* ]]; then
  STORY_FILE="$1"
fi

FRESH_MODE="0"
for arg in "$@"; do
  if [[ "$arg" == "--fresh" ]]; then
    FRESH_MODE="1"
  fi
done

echo "==> [1/3] Validating story script (free dry-run parse)..."
if [[ -n "$STORY_FILE" ]]; then
  if ! "$PYTHON" "$ROOT_DIR/run.py" parse "$STORY_FILE" > /dev/null; then
    echo "ERROR: Script validation failed. Exiting immediately without calling Gemini APIs." >&2
    exit 1
  fi
else
  if ! "$PYTHON" "$ROOT_DIR/run.py" parse > /dev/null; then
    echo "ERROR: Script validation failed. Exiting immediately without calling Gemini APIs." >&2
    exit 1
  fi
fi
echo "    Script parsed successfully."

# Inspect checkpoint / existing story progress under logging/
RUN_LOG="$LOGGING_DIR/story_run.log"
STORY_NAME=""
STORY_RUN_ID=""
IS_RESUMING="0"
STATUS_JSON=""
if [[ -n "$STORY_FILE" ]]; then
  STATUS_JSON=$(LOGGING_DIR="$LOGGING_DIR" OUTPUT_BASE_DIR="$ROOT_DIR/output" IMAGES_OUTPUT_DIR="$ROOT_DIR/images_generated" THUMBNAILS_OUTPUT_DIR="$ROOT_DIR/thumbnails" "$PYTHON" "$ROOT_DIR/run.py" status "$STORY_FILE" 2>/dev/null || true)
else
  STATUS_JSON=$(LOGGING_DIR="$LOGGING_DIR" OUTPUT_BASE_DIR="$ROOT_DIR/output" IMAGES_OUTPUT_DIR="$ROOT_DIR/images_generated" THUMBNAILS_OUTPUT_DIR="$ROOT_DIR/thumbnails" "$PYTHON" "$ROOT_DIR/run.py" status 2>/dev/null || true)
fi

if [[ -n "$STATUS_JSON" ]]; then
  RUN_LOG=$("$PYTHON" -c "import json, sys; d=json.loads(sys.stdin.read()); print(d.get('log_path') or '')" <<< "$STATUS_JSON" 2>/dev/null || echo "$LOGGING_DIR/story_run.log")
  STORY_NAME=$("$PYTHON" -c "import json, sys; d=json.loads(sys.stdin.read()); print(d.get('story_name') or '')" <<< "$STATUS_JSON" 2>/dev/null || echo "")
  STORY_RUN_ID=$("$PYTHON" -c "import json, sys; d=json.loads(sys.stdin.read()); print(d.get('run_id') or '')" <<< "$STATUS_JSON" 2>/dev/null || echo "")
  IS_RESUMING=$("$PYTHON" -c "import json, sys; d=json.loads(sys.stdin.read()); print('1' if d.get('is_resuming') else '0')" <<< "$STATUS_JSON" 2>/dev/null || echo "0")
  if [[ "$FRESH_MODE" == "1" ]]; then
    IS_RESUMING="0"
  fi
  "$PYTHON" -c "
import json, sys
d = json.loads(sys.stdin.read())
done_a, pend_a = d['completed_audio'], d['pending_audio']
done_i, pend_i = d['completed_images'], d['pending_images']
tot_a, tot_i = len(done_a) + len(pend_a), len(done_i) + len(pend_i)
if done_a or done_i:
    print(f\"==> Checkpoint / existing assets found for '{d['story_name']}' (status: {d['status']})\")
    print(f'    Audio done:  {len(done_a)}/{tot_a} | Remaining: {pend_a if pend_a else \"none\"}')
    print(f'    Images done: {len(done_i)}/{tot_i} | Remaining: {pend_i if pend_i else \"none\"}')
    print(f\"    Resuming existing dashboard & pending items (pass --fresh to restart from Scene 1).\")
else:
    print(f\"==> Starting fresh run & new dashboard for '{d['story_name']}' (checkpoint: {d['checkpoint_path']})\")
" <<< "$STATUS_JSON" 2>/dev/null || true
fi

DASHBOARD_BASE_URL="http://localhost:${DASHBOARD_PORT}/dashboard"
DASHBOARD_URL="$DASHBOARD_BASE_URL"
if [[ -n "$STORY_RUN_ID" ]]; then
  DASHBOARD_QUERY=$("$PYTHON" -c "import sys, urllib.parse; print(urllib.parse.urlencode({'run_id': sys.argv[1], 'story_name': sys.argv[2]}))" "$STORY_RUN_ID" "$STORY_NAME")
  DASHBOARD_URL="${DASHBOARD_BASE_URL}?${DASHBOARD_QUERY}"
fi

if [[ "$NO_DASHBOARD" != "1" ]]; then
  if [[ "$IS_RESUMING" == "1" && -n "$STORY_NAME" ]]; then
    echo "==> [2/3] Resuming existing dashboard for '${STORY_NAME}' at ${DASHBOARD_URL} ..."
  elif [[ -n "$STORY_NAME" ]]; then
    echo "==> [2/3] Launching new story dashboard for '${STORY_NAME}' at ${DASHBOARD_URL} ..."
  else
    echo "==> [2/3] Launching live dashboard at ${DASHBOARD_URL} ..."
  fi
  PORT_IN_USE=$("$PYTHON" -c "import socket; s=socket.socket(); rc=s.connect_ex(('127.0.0.1', int('${DASHBOARD_PORT}'))); s.close(); print('1' if rc == 0 else '0')")
  if [[ "$PORT_IN_USE" == "1" ]]; then
    echo "    Dashboard server already listening on port ${DASHBOARD_PORT}."
  else
    OUTPUT_BASE_DIR="$ROOT_DIR/output" "$PYTHON" -m story_narrator serve --host 127.0.0.1 --port "$DASHBOARD_PORT" > "$DASHBOARD_LOG" 2>&1 &
    DASHBOARD_PID=$!

    # Wait up to 6 seconds for server startup (via /health or startup log)
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
      if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${DASHBOARD_PORT}/health', timeout=1)" >/dev/null 2>&1; then
        break
      fi
      if grep -q "Application startup complete" "$DASHBOARD_LOG" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    echo "    Live dashboard running at ${DASHBOARD_URL} (PID ${DASHBOARD_PID})"
  fi

  if [[ "$OPEN_BROWSER" == "1" ]]; then
    if command -v open >/dev/null 2>&1; then
      open "$DASHBOARD_URL" >/dev/null 2>&1 || true
    elif command -v xdg-open >/dev/null 2>&1; then
      xdg-open "$DASHBOARD_URL" >/dev/null 2>&1 || true
    fi
  fi
else
  echo "==> [2/3] Skipping dashboard launch (NO_DASHBOARD=1)."
fi

echo "==> [3/3] Running StoryNarrator (logging to ${RUN_LOG})..."
{
  echo "============================================================"
  echo "Run started at $(date '+%Y-%m-%d %H:%M:%S')"
  echo "============================================================"
} >> "$RUN_LOG"

if [[ $# -gt 0 ]]; then
  LOGGING_DIR="$LOGGING_DIR" "$PYTHON" "$ROOT_DIR/run.py" generate "$@" 2>&1 | tee -a "$RUN_LOG"
else
  LOGGING_DIR="$LOGGING_DIR" "$PYTHON" "$ROOT_DIR/run.py" generate 2>&1 | tee -a "$RUN_LOG"
fi

echo "==> All steps completed successfully!"
if [[ "$NO_DASHBOARD" != "1" ]]; then
  echo "==> Live dashboard: ${DASHBOARD_URL}"
  if [[ -n "$DASHBOARD_PID" && "$DASHBOARD_WAIT" == "1" ]]; then
    echo "    Dashboard server is running. Press Ctrl+C when done viewing."
    wait "$DASHBOARD_PID"
  fi
fi

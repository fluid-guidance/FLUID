#!/usr/bin/env bash
# Start a dedicated OpenAI-compatible service. Pass deployment flags after the role.
# See docs/baselines.md and docs/evaluation.md for examples.
set -euo pipefail
ROLE=${1:?role: judge | joyai}
shift
: "${MODEL_PATH:?MODEL_PATH (local weights directory)}"
: "${SERVED_NAME:?SERVED_NAME (model ID requested by clients)}"
PORT=${PORT:-8000}
HOST=${HOST:-127.0.0.1}
ENDPOINT_FILE=${ENDPOINT_FILE:-./${ROLE}.endpoint}
LOG_FILE=${LOG_FILE:-./vllm_${ROLE}.log}
case "$ROLE" in
  judge) MM='{"image": 1}' ;;
  joyai) MM='{"image": 140}' ;;  # full visual history window
  *) echo "unknown role $ROLE (judge | joyai)" >&2; exit 2 ;;
esac
echo "http://$HOST:$PORT" > "$ENDPOINT_FILE"
echo "[serve_vllm] role=$ROLE served=$SERVED_NAME endpoint=$(cat "$ENDPOINT_FILE") log=$LOG_FILE"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" --served-model-name "$SERVED_NAME" \
  --host "$HOST" --port "$PORT" --limit-mm-per-prompt "$MM" "$@" > "$LOG_FILE" 2>&1

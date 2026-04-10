#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

INDEX_PATH="${INDEX_PATH:-}"
CORPUS_PATH="${CORPUS_PATH:-}"
if [[ -z "${INDEX_PATH}" || -z "${CORPUS_PATH}" ]]; then
  echo "Please set INDEX_PATH and CORPUS_PATH."
  exit 1
fi

RETRIEVER_MODEL="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
TOPK="${TOPK:-3}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
HEALTH_CHECK="${HEALTH_CHECK:-true}"
HEALTH_URL="${HEALTH_URL:-http://${HOST}:${PORT}/health}"
MAX_RETRIES="${MAX_RETRIES:-30}"
SLEEP_SECONDS="${SLEEP_SECONDS:-5}"

cd "${PROJECT_DIR}"

CMD=(
  uv run --extra retriever python -m myrl.retriever.server
  --index-path "${INDEX_PATH}"
  --corpus-path "${CORPUS_PATH}"
  --model-name "${RETRIEVER_MODEL}"
  --topk "${TOPK}"
  --host "${HOST}"
  --port "${PORT}"
)

echo "Launching retriever..."
echo "  index_path: ${INDEX_PATH}"
echo "  corpus_path: ${CORPUS_PATH}"
echo "  model: ${RETRIEVER_MODEL}"
echo "  topk: ${TOPK}"
echo "  host: ${HOST}"
echo "  port: ${PORT}"

"${CMD[@]}" > retriever_launch.log 2>&1 &
RETRIEVER_PID=$!
echo "Retriever started in background. PID=${RETRIEVER_PID}, log=./retriever_launch.log"

if [[ "${HEALTH_CHECK}" == "true" ]]; then
  echo "Checking retriever health: ${HEALTH_URL}"
  retry_count=0
  while true; do
    if curl -s "${HEALTH_URL}" | grep -q '"status":"ok"'; then
      echo "Retriever is healthy."
      break
    fi
    retry_count=$((retry_count + 1))
    if [[ "${retry_count}" -ge "${MAX_RETRIES}" ]]; then
      echo "Retriever failed health check after ${MAX_RETRIES} retries."
      exit 1
    fi
    sleep "${SLEEP_SECONDS}"
  done
fi

wait "${RETRIEVER_PID}"

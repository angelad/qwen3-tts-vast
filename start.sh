#!/usr/bin/env bash
set -euo pipefail

mkdir -p /opt/vast-tts /opt/workspace
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PORT="${MODEL_PORT:-8000}"
export MODEL_LOG_FILE="${MODEL_LOG_FILE:-/opt/workspace/model.log}"
export WORKER_PORT="${WORKER_PORT:-3000}"
export USE_SSL="${USE_SSL:-false}"
export REPORT_ADDR="${REPORT_ADDR:-https://run.vast.ai}"
export HF_HOME="${HF_HOME:-/opt/workspace/hf_cache}"

mkdir -p "${HF_HOME}"

if [[ "${SERVERLESS:-false}" == "true" || "${VAST_SERVERLESS:-0}" == "1" || -n "${PYWORKER_PORT:-}" ]]; then
    python "${SCRIPT_DIR}/tts_server.py" 2>&1 | tee "${MODEL_LOG_FILE}" &
    exec python "${SCRIPT_DIR}/worker.py"
else
    exec python "${SCRIPT_DIR}/tts_server.py"
fi

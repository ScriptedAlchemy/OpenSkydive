#!/usr/bin/env bash
# Launch the OpenSkydive-9B motor server (SASH) in its verified default
# configuration: dense K=880 visual tokens, experimental sparse router disabled.
#
# Usage:
#   MODEL_PATH=/path/to/OpenSkydive-9B-v0.1-pre-alpha bash server/launch_motor.sh
#
# Environment:
#   MODEL_PATH            Checkpoint directory (required unless saved by setup.sh).
#   HOST                  Bind address (default 127.0.0.1). The server has NO
#                         authentication: only bind a non-loopback address on a
#                         network you trust, or tunnel with `ssh -L` instead.
#   PORT                  Port (default 19891).
#   CUDA_VISIBLE_DEVICES  Pick the GPU, e.g. CUDA_VISIBLE_DEVICES=0.
#   SASH_ROOT             Upstream checkout made by setup.sh (default server/.sash).
#   PYTHON_BIN            Python to use (default: the installer's .venv).
#   LOG_FILE              Request log (JSONL). Default: server/logs/motor_<port>.jsonl
#
# Endpoints: GET /health · POST /v1/chat/completions · POST /reset
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SASH_ROOT=${SASH_ROOT:-$HERE/.sash}
SASH_DIR="$SASH_ROOT/server"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-19891}

[[ -f "$SASH_DIR/start.sh" ]] || { echo "ERROR: $SASH_DIR/start.sh not found. Run server/setup.sh first." >&2; exit 1; }
[[ -f "$SASH_ROOT/.openskydive-patch-applied" ]] || { echo "ERROR: OpenSkydive patch not applied in $SASH_ROOT. Run server/setup.sh." >&2; exit 1; }
if [[ -n "${MODEL_PATH:-}" && ! -f "$MODEL_PATH/config.json" ]]; then
    echo "ERROR: no config.json in MODEL_PATH=$MODEL_PATH" >&2; exit 1
fi

mkdir -p "$HERE/logs"
LOG_FILE=${LOG_FILE:-$HERE/logs/motor_${PORT}.jsonl}

# Dense K=880 is the verified default for v0.1-pre-alpha. The sparse visual
# router (recurrent_router.pt) is experimental and not wired up in this release.
export DISABLE_ROUTER=1
export ENABLE_ROUTER=0

export ATTENTION_BACKEND="${ATTENTION_BACKEND:-sdpa}"
export KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
export DISABLE_NATIVE_KV_LOGTREE="${DISABLE_NATIVE_KV_LOGTREE:-1}"
export MTP_KV_LEN="${MTP_KV_LEN:-2048}"
export MTP_LOCAL_MAX_CHUNK="${MTP_LOCAL_MAX_CHUNK:-128}"
export SERVER_HOST="$HOST"
export PORT
[[ -z "${MODEL_PATH:-}" ]] || export MODEL_PATH
[[ -z "${PYTHON_BIN:-}" ]] || export PYTHON_BIN

echo "[launch_motor] model=${MODEL_PATH:-<saved by setup.sh>} mode=dense(K=880) listen=http://${HOST}:${PORT}"
if [[ "$HOST" != 127.0.0.1 && "$HOST" != localhost ]]; then
    echo "[launch_motor] WARNING: binding ${HOST} exposes an unauthenticated server to that network." >&2
fi

cd "$SASH_DIR"
exec bash "$SASH_DIR/start.sh" \
    --reasoning \
    --reasoning-history-rounds 4 \
    --reasoning-temperature 0.05 \
    --force-thinking-steps 5 \
    --action-window-frames 5 \
    --action-temperature 0.01 \
    --idle-reset-secs 3600 \
    --log-file "$LOG_FILE" \
    --run-note "openskydive_v01_pre_alpha"

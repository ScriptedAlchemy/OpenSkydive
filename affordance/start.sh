#!/usr/bin/env bash
# Start the OpenSkydive three-model runtime on this desktop.
#
# Launches the desktop agent (screen capture + input) and the Affordance
# runtime (voice, planner and motor lanes), waits until both are healthy, and
# leaves the agent idle until you give it a goal with talk.py.
#
#   export AFFORDANCE_HOME=/path/to/affordance      # checkout with a release build
#   ./start.sh
#
# Then, in another terminal:   python3 talk.py
#
# Environment (PLANNER_BASE_URL and PLANNER_MODEL are required for openai):
#   AFFORDANCE_HOME   Affordance checkout (needs target/release/affordance,
#                     views/ and tokenizer files; see README.md).
#   SASH_URL          Motor server            (default http://127.0.0.1:19891)
#   PLANNER_BACKEND   deepseek (default) or openai (Chat Completions)
#   PLANNER_BASE_URL  API base including /v1 for openai
#   PLANNER_MODEL     Served model ID for openai
#   PLANNER_MAX_TOKENS  Max reply tokens for openai (default 4096)
#   PLANNER_API_KEY_FILE  Optional file with a PLANNER_API_KEY=value line
#   DEEPSEEK_URL      Planner server (SGLang) (default http://127.0.0.1:30001)
#   DISPLAY           X11 display to control  (default: your session's)
#   AGENT_PYTHON      Python for the desktop agent (default python3)
#   VOICE_PYTHON      Python with faster-whisper for speech (default python3)
#   LISTEN            Control address         (default 127.0.0.1:8896)
#   AGENT_PORT        Desktop agent port      (default 8000)
#   VM_AGENT_URL      Use a desktop agent that is already running elsewhere
#                     (for example inside a VM) instead of starting one here.
#   SKYDIVE_CONTROL_TOKEN  Shared secret for the desktop agent (generated if unset).
#   SKYDIVE_OBJECTIVE Start working on this right away instead of waiting.
#
# Ctrl+C stops everything and releases any held keys or buttons.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
note() { printf '[start] %s\n' "$*"; }

: "${AFFORDANCE_HOME:?Set AFFORDANCE_HOME to your Affordance checkout (see README.md)}"
AFFORDANCE_BIN=${AFFORDANCE_BIN:-$AFFORDANCE_HOME/target/release/affordance}
SASH_URL=${SASH_URL:-http://127.0.0.1:19891}
DEEPSEEK_URL=${DEEPSEEK_URL:-http://127.0.0.1:30001}
LISTEN=${LISTEN:-127.0.0.1:8896}
AGENT_PORT=${AGENT_PORT:-8000}
AGENT_PYTHON=${AGENT_PYTHON:-python3}
export VOICE_PYTHON=${VOICE_PYTHON:-python3}
export VOICE_BRIDGE="$HERE/voice_bridge.py"
export SKYDIVE_CONTROL_TOKEN=${SKYDIVE_CONTROL_TOKEN:-$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')}
RUN_DIR=${RUN_DIR:-$HERE/.affordance/run-$(date +%Y%m%d-%H%M%S)}
START_IDLE=1
[[ -n "${SKYDIVE_OBJECTIVE:-}" ]] && START_IDLE=0
# With no objective the runtime would start on a built-in example task, so give
# it an inert one; it is stopped again right after launch (see below).
export SKYDIVE_OBJECTIVE=${SKYDIVE_OBJECTIVE:-"Wait for the user. Do not move the mouse, click or type."}

command -v curl >/dev/null || fail 'curl is required'
[[ -x "$AFFORDANCE_BIN" ]] || fail "no affordance binary at $AFFORDANCE_BIN (run: cargo build --release in $AFFORDANCE_HOME)"

require_tokenizer() {
    local path="$AFFORDANCE_HOME/ref/tokenizers/$1"
    [[ -f "$path" ]] || fail "missing tokenizer $path (README.md, step 2)"
}

# Pipe the header to curl so the bearer token stays out of process arguments.
planner_headers() {
    [[ -n "${PLANNER_API_KEY_FILE:-}" ]] || return 0
    LC_ALL=C awk '
        /^[[:space:]]*(export +)?PLANNER_API_KEY[[:space:]]*=/ {
            sub(/^[^=]*=[[:space:]]*/, "")
            sub(/[[:space:]]+$/, "")
            count++
            key = $0
        }
        END {
            if (count != 1 || key !~ /^[[:graph:]]+$/ || key ~ /^["\047]/) exit 1
            print "Authorization: Bearer " key
        }
    ' < "$PLANNER_API_KEY_FILE" || fail 'Expected one PLANNER_API_KEY=value line in PLANNER_API_KEY_FILE'
}

deployment=(-f "$HERE/affordance.sash.yaml")
require_tokenizer LumineResearch__Lumine2.json
case "${PLANNER_BACKEND:-deepseek}" in
    deepseek)
        require_tokenizer deepseek-ai__DeepSeek-V4.1-Flash-1214.json
        # /health on some SGLang servers runs a generation and can be slow under load.
        curl -fsS -m 10 "$DEEPSEEK_URL/v1/models" >/dev/null 2>&1 || curl -fsS -m 30 "$DEEPSEEK_URL/health" >/dev/null 2>&1 \
            || fail "planner server not reachable at $DEEPSEEK_URL (set DEEPSEEK_URL; see README.md, step 4)"
        note "planner $DEEPSEEK_URL"
        ;;
    openai)
        : "${PLANNER_BASE_URL:?Set PLANNER_BASE_URL to the API base, e.g. http://127.0.0.1:8080/v1}"
        : "${PLANNER_MODEL:?Set PLANNER_MODEL to the served vision model ID}"
        PLANNER_BASE_URL=${PLANNER_BASE_URL%/}
        export PLANNER_BASE_URL PLANNER_MODEL
        [[ "$PLANNER_BASE_URL" =~ ^https?://[^/?#@[:space:]]+(/[^?#[:space:]]*)?$ && "$PLANNER_BASE_URL" != */chat/completions ]] \
            || fail 'PLANNER_BASE_URL must be an HTTP(S) API base without credentials, query, fragment or /chat/completions'
        deployment+=(-f "$HERE/affordance.openai.yaml")
        if [[ -n "${PLANNER_API_KEY_FILE:-}" ]]; then
            [[ -f "$PLANNER_API_KEY_FILE" && -r "$PLANNER_API_KEY_FILE" ]] || fail 'PLANNER_API_KEY_FILE must be a readable file'
            # --set parses YAML. Quote the path as a single string, including any # or '.
            key_path=${PLANNER_API_KEY_FILE//\'/\'\'}
            deployment+=(--set "models.chat_planner.key_file='$key_path'"
                         --set models.chat_planner.key_name=PLANNER_API_KEY)
        fi
        if [[ -n "${PLANNER_MAX_TOKENS:-}" ]]; then
            [[ "$PLANNER_MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] && (( PLANNER_MAX_TOKENS >= 128 )) \
                || fail 'PLANNER_MAX_TOKENS must be an integer >= 128'
            deployment+=(--set "instances[0].props.planner_max_tokens=$PLANNER_MAX_TOKENS")
        fi
        # Chat-only servers may omit model listing. Reject explicit auth failures
        # before the desktop agent starts, even when a key file was supplied.
        status=$(planner_headers | curl -qgsS -m 10 -H @- -o /dev/null -w '%{http_code}' "$PLANNER_BASE_URL/models") \
            || fail 'planner probe failed (check PLANNER_BASE_URL and PLANNER_API_KEY_FILE)'
        case "$status" in
            2??|404|405) ;;
            401|403) fail "planner denied access (HTTP $status, check PLANNER_API_KEY_FILE)" ;;
            *) fail "planner probe returned HTTP $status (check PLANNER_BASE_URL)" ;;
        esac
        note "planner $PLANNER_MODEL at $PLANNER_BASE_URL"
        ;;
    *) fail 'PLANNER_BACKEND must be deepseek or openai' ;;
esac

curl -fsS -m 5 "$SASH_URL/health" >/dev/null \
    || fail "motor server not reachable at $SASH_URL (start it with ../server/launch_motor.sh, or set SASH_URL)"
note "motor   $SASH_URL"

AGENT_PID=""
SERVE_PID=""
cleanup() {
    trap - EXIT INT TERM
    [[ -n "$SERVE_PID" ]] && kill "$SERVE_PID" 2>/dev/null || true
    if [[ -n "$AGENT_PID" ]]; then
        # Ask the agent to let go of everything before it exits.
        curl -fsS -m 2 -X POST -H "X-Skydive-Token: $SKYDIVE_CONTROL_TOKEN" \
            "http://127.0.0.1:$AGENT_PORT/release_held" -H 'content-type: application/json' -d '{}' >/dev/null 2>&1 || true
        kill "$AGENT_PID" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
    note "stopped"
}
trap cleanup EXIT INT TERM

mkdir -p "$RUN_DIR"
if [[ -z "${VM_AGENT_URL:-}" ]]; then
    [[ -n "${DISPLAY:-}" ]] || fail 'DISPLAY is not set: run this from a terminal inside the X11 desktop you want controlled'
    export VM_AGENT_URL="http://127.0.0.1:$AGENT_PORT"
    "$AGENT_PYTHON" "$HERE/desktop_agent/in_vm_stream_agent.py" --host 127.0.0.1 --port "$AGENT_PORT" \
        > "$RUN_DIR/desktop_agent.log" 2>&1 &
    AGENT_PID=$!
    for _ in $(seq 1 40); do
        kill -0 "$AGENT_PID" 2>/dev/null || { cat "$RUN_DIR/desktop_agent.log" >&2; fail 'the desktop agent exited (see above)'; }
        curl -fsS -m 2 -H "X-Skydive-Token: $SKYDIVE_CONTROL_TOKEN" "$VM_AGENT_URL/health" >/dev/null 2>&1 && break
        sleep 0.5
    done
    curl -fsS -m 2 -H "X-Skydive-Token: $SKYDIVE_CONTROL_TOKEN" "$VM_AGENT_URL/health" >/dev/null \
        || fail "the desktop agent did not come up (see $RUN_DIR/desktop_agent.log)"
    note "desktop agent on DISPLAY=$DISPLAY ($VM_AGENT_URL)"
else
    export VM_AGENT_URL
    curl -fsS -m 5 -H "X-Skydive-Token: $SKYDIVE_CONTROL_TOKEN" "$VM_AGENT_URL/health" >/dev/null \
        || fail "desktop agent not reachable at $VM_AGENT_URL (is SKYDIVE_CONTROL_TOKEN the same on both sides?)"
    note "desktop agent $VM_AGENT_URL (external)"
fi

export AFFORDANCE_HOME SASH_URL DEEPSEEK_URL
"$AFFORDANCE_BIN" serve "$HERE" "${deployment[@]}" \
    --listen "$LISTEN" --control "$RUN_DIR/control.sock" --dir "$RUN_DIR/journal" \
    > "$RUN_DIR/runtime.log" 2>&1 &
SERVE_PID=$!
for _ in $(seq 1 60); do
    kill -0 "$SERVE_PID" 2>/dev/null || { tail -20 "$RUN_DIR/runtime.log" >&2; fail 'the runtime exited (see above)'; }
    curl -fsS -m 2 "http://$LISTEN/status" >/dev/null 2>&1 && break
    sleep 0.5
done
curl -fsS -m 2 "http://$LISTEN/status" >/dev/null || fail "the runtime did not come up (see $RUN_DIR/runtime.log)"

if ((START_IDLE)); then
    curl -fsS -m 5 "http://$LISTEN/intent" -H 'content-type: application/json' \
        -d '{"emergency": true, "forced_kind": "kill"}' >/dev/null || fail 'could not put the runtime on hold'
    note "runtime up and holding still, waiting for a goal"
else
    note "runtime up, working on: $SKYDIVE_OBJECTIVE"
fi

cat <<EOF

  OpenSkydive is running.   Control: http://$LISTEN   Logs: $RUN_DIR

  Talk to it from another terminal:
      python3 $HERE/talk.py --url http://$LISTEN
  Stop it at any time:  type "stop" there, say "stop", or press Ctrl+C here.

EOF
wait "$SERVE_PID"

#!/usr/bin/env bash
# Set up the OpenSkydive motor server.
#
# The motor is served by SASH, the real-time engine from LumineResearch/Lumine2
# (Apache-2.0). This script:
#   1. clones upstream at the exact commit OpenSkydive was evaluated against,
#   2. applies server/patches/0001-openskydive-sash-motor.patch,
#   3. runs the upstream installer (build tools, CUDA 13.0, Python 3.13, deps).
#
# Usage:
#   bash server/setup.sh --model-path /path/to/OpenSkydive-9B-v0.1-pre-alpha
#
# Options:
#   --model-path DIR   Local checkpoint directory (must contain config.json).
#   --sash-root DIR    Where to put the upstream checkout (default: server/.sash).
#   --no-install       Clone + patch only; skip the upstream installer.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
UPSTREAM_URL=${SASH_UPSTREAM_URL:-https://github.com/LumineResearch/Lumine2.git}
UPSTREAM_COMMIT=cebe9b4d904ee9d145221cc91bb449529de4465f
PATCH="$HERE/patches/0001-openskydive-sash-motor.patch"
SASH_ROOT=${SASH_ROOT:-$HERE/.sash}
MODEL_DIR=${MODEL_PATH:-}
RUN_INSTALL=1

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; shift 2 ;;
        --sash-root)  (($# >= 2)) || fail '--sash-root needs a directory';  SASH_ROOT=$2; shift 2 ;;
        --no-install) RUN_INSTALL=0; shift ;;
        -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done

command -v git >/dev/null || fail 'git is required'
[[ -f "$PATCH" ]] || fail "Missing patch file: $PATCH"

if [[ ! -d "$SASH_ROOT/.git" ]]; then
    printf '[setup] Cloning %s\n' "$UPSTREAM_URL"
    git clone --quiet "$UPSTREAM_URL" "$SASH_ROOT"
fi
cd "$SASH_ROOT"

MARKER="$SASH_ROOT/.openskydive-patch-applied"
if [[ -f "$MARKER" ]]; then
    printf '[setup] Patch already applied in %s\n' "$SASH_ROOT"
else
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] \
        || fail "$SASH_ROOT has local changes; move it aside or pass a fresh --sash-root"
    git fetch --quiet origin "$UPSTREAM_COMMIT" 2>/dev/null || true
    git -c advice.detachedHead=false checkout --quiet "$UPSTREAM_COMMIT"
    git apply --check "$PATCH" || fail 'Patch does not apply to the pinned upstream commit'
    git apply "$PATCH"
    printf '%s\n' "$UPSTREAM_COMMIT" > "$MARKER"
    printf '[setup] Applied OpenSkydive patch on upstream %s\n' "${UPSTREAM_COMMIT:0:12}"
fi

if ((RUN_INSTALL)); then
    [[ -n "$MODEL_DIR" ]] || fail 'Pass --model-path /path/to/OpenSkydive-9B-v0.1-pre-alpha (or use --no-install)'
    [[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download the checkpoint first (see README)."
    printf '[setup] Running the upstream installer (may ask for sudo to install build tools / CUDA 13.0)\n'
    bash "$SASH_ROOT/server/install.sh" --model-path "$MODEL_DIR"
fi

printf '\n[setup] Done. Start the motor with:\n  MODEL_PATH=%s bash %s/launch_motor.sh\n' \
    "${MODEL_DIR:-/path/to/OpenSkydive-9B-v0.1-pre-alpha}" "$HERE"

#!/usr/bin/env bash
# Legacy topology selector; the two standalone implementations live in scripts/.
set -euo pipefail
PLATFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ "${NNODES:-2}" == 1 ]]; then
    exec bash "$PLATFORM_DIR/scripts/pretrain_single.sh" "$@"
fi
exec bash "$PLATFORM_DIR/scripts/pretrain_multi.sh" "$@"

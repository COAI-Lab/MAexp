#!/usr/bin/env bash
# Compatibility entry; primary scripts are in scripts/.
set -euo pipefail
PLATFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec bash "$PLATFORM_DIR/scripts/pretrain_single.sh" "$@"

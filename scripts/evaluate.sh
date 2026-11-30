#!/usr/bin/env bash
# Common options: --config YAML, --check. PYTHON selects the interpreter.
set -euo pipefail
PLATFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$PLATFORM_DIR/.venv/bin/python}"
export PYTHONPATH="$PLATFORM_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
exec "$PYTHON" -u -m maexp --require-block evaluation --config "$PLATFORM_DIR/configs/evaluation/maze/voronoi.yaml" "$@"

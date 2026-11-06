#!/usr/bin/env bash
# Run from any directory. PYTHON must select an environment containing PyTorch.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM_DIR="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
CONFIG="${1:-$PLATFORM_DIR/configs/pretrain/pretrain_taskexp_four_sources.yaml}"
PYTHON="${PYTHON:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export PYTHONPATH="$PLATFORM_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# Fail clearly before spawning workers if this is not an eight-GPU machine.
"$PYTHON" - "$CONFIG" "$NPROC_PER_NODE" <<'PY'
import sys
import torch
from maexp.core.config import load_config
config = load_config(sys.argv[1])
if config['experiment']['mode'] != 'pretrain':
    raise SystemExit('The launch configuration must select experiment.mode: pretrain')
count = int(sys.argv[2])
if count < 1:
    raise SystemExit('NPROC_PER_NODE must be positive')
if config['pretrain']['device'] == 'cuda' and torch.cuda.device_count() < count:
    raise SystemExit('Requested {} GPUs, but only {} are visible. Set NPROC_PER_NODE or CUDA_VISIBLE_DEVICES.'.format(count, torch.cuda.device_count()))
print('Preparing dataset before launching {} workers from {}'.format(count, sys.argv[1]), flush=True)
PY
export MAEXP_INDEX_SESSION="$("$PYTHON" -c 'import uuid; print(uuid.uuid4().hex)')"
"$PYTHON" -u -m maexp.pretrain.index --config "$CONFIG"
exec "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" --module maexp --config "$CONFIG"

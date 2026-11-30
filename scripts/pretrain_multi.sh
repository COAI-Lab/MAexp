#!/usr/bin/env bash
# Run from any directory. PYTHON must select an environment containing PyTorch.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
export NNODES="${NNODES:-2}"
if ! [[ "$NNODES" =~ ^[1-9][0-9]*$ ]] || (( NNODES < 2 )); then
    echo 'NNODES must be an integer >= 2; use pretrain_single.sh for one node' >&2
    exit 2
fi
CONFIG="$PLATFORM_DIR/configs/pretrain/taskexp.yaml"
CHECK=0
POSITIONAL=0
while (( $# )); do
    case "$1" in
        --config) CONFIG="${2:?--config requires a YAML path}"; shift 2 ;;
        --check) CHECK=1; shift ;;
        --help|-h)
            echo 'Usage: bash scripts/pretrain_multi.sh [--config YAML] [--check]'
            echo 'Options: PYTHON, NPROC_PER_NODE, NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT'
            exit 0 ;;
        -*) echo "Unknown option: $1" >&2; exit 2 ;;
        *)
            if (( POSITIONAL )); then echo "Unexpected argument: $1" >&2; exit 2; fi
            CONFIG="$1"; POSITIONAL=1; shift ;;
    esac
done
if (( CHECK )); then
    export PYTHONPATH="$PLATFORM_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
    exec "${PYTHON:-python}" -m maexp --require-block pretrain --config "$CONFIG" --check
fi
PYTHON="${PYTHON:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${NODE_RANK:-${RANK:-}}"
if ! [[ "$NODE_RANK" =~ ^(0|[1-9][0-9]*)$ ]] || (( NODE_RANK >= NNODES )); then
    echo 'NODE_RANK must be an integer from 0 to NNODES-1 on each node' >&2
    exit 2
fi
if [[ -z "${MASTER_ADDR:-}" ]]; then
    echo 'MASTER_ADDR must identify node 0 and be reachable from every node' >&2
    exit 2
fi
MASTER_PORT="${MASTER_PORT:-29500}"
if ! [[ "$MASTER_PORT" =~ ^[1-9][0-9]*$ ]] || (( MASTER_PORT > 65535 )); then
    echo 'MASTER_PORT must be an integer from 1 to 65535' >&2
    exit 2
fi
export PYTHONPATH="$PLATFORM_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# Validate the per-node device count before spawning workers.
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
# run_pretrain shares a fresh validation session through the rendezvous store
# before starting NCCL. Unrelated per-node UUIDs would separate that store's keys.
unset MAEXP_INDEX_SESSION
echo "Launching $NNODES nodes x $NPROC_PER_NODE workers; node rank $NODE_RANK; shared data preparation before NCCL"
exec "$PYTHON" -m torch.distributed.run --nnodes="$NNODES" --node_rank="$NODE_RANK" \
    --nproc_per_node="$NPROC_PER_NODE" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
    --module maexp --config "$CONFIG"

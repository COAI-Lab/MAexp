#!/usr/bin/env bash
# Run once on EACH node, with NODE_RANK=0/1 and the same MASTER_ADDR.
# DLC may supply RANK and MASTER_ADDR. This is Ray, not a torchrun job.
set -euo pipefail
PLATFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$PLATFORM_DIR/.venv-rl/bin/python}"
CONFIG="$PLATFORM_DIR/configs/rl/vda2c_mixed.yaml"
CHECK=0
OVERRIDES=()
while (( $# )); do
    case "$1" in
        --config) CONFIG="${2:?--config requires a YAML path}"; shift 2 ;;
        --check) CHECK=1; shift ;;
        --algorithm|--init-checkpoint) OVERRIDES+=("$1" "${2:?option requires a value}"); shift 2 ;;
        --help|-h)
            echo 'Usage: NODE_RANK=0|1 MASTER_ADDR=<head-IP> bash scripts/rl_multi.sh [--config YAML] [--algorithm NAME] [--init-checkpoint FILE] [--check]'
            echo 'Options: PYTHON, RAY_PORT=6379, NODE_IP_ADDRESS, NUM_CPUS=16, CLUSTER_TIMEOUT=600, OBJECT_STORE_MEMORY=8589934592'
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
export PYTHONPATH="$PLATFORM_DIR/src/maexp/rl/compat_startup:$PLATFORM_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
if (( CHECK )); then
    "$PYTHON" -B -m maexp.rl.cluster --config "$CONFIG" "${OVERRIDES[@]}" --check
    exec "$PYTHON" -B -m maexp.rl.marllib_runner --config "$CONFIG" "${OVERRIDES[@]}" --check
fi
NODE_RANK="${NODE_RANK:-${RANK:-}}"
if [[ "$NODE_RANK" != 0 && "$NODE_RANK" != 1 ]]; then
    echo 'NODE_RANK (or DLC RANK) must be 0 or 1; invoke once per node' >&2; exit 2
fi
: "${MASTER_ADDR:?Set MASTER_ADDR to the reachable head-node IP or hostname}"
if [[ "${NNODES:-2}" != 2 ]]; then
    echo 'This launcher requires exactly two nodes' >&2; exit 2
fi
RAY_PORT="${RAY_PORT:-6379}"
NUM_CPUS="${NUM_CPUS:-16}"
export CLUSTER_TIMEOUT="${CLUSTER_TIMEOUT:-600}"
if ! [[ "$RAY_PORT" =~ ^[1-9][0-9]*$ ]] || (( RAY_PORT > 65535 )); then
    echo 'RAY_PORT must be between 1 and 65535' >&2; exit 2
fi
if ! [[ "$NUM_CPUS" =~ ^[1-9][0-9]*$ ]] || (( NUM_CPUS < 9 )); then
    echo 'NUM_CPUS must be at least 9 and no larger than the CPUs allocated to each node' >&2; exit 2
fi
export RAY_ADDRESS="$MASTER_ADDR:$RAY_PORT"
"$PYTHON" -B -m maexp.rl.cluster --config "$CONFIG" "${OVERRIDES[@]}"
START=("$PYTHON" -B -m ray.scripts.scripts start --num-gpus=8 --num-cpus="$NUM_CPUS"
       --object-store-memory="${OBJECT_STORE_MEMORY:-8589934592}" --block)
if [[ -n "${NODE_IP_ADDRESS:-}" ]]; then
    START+=(--node-ip-address="$NODE_IP_ADDRESS")
fi
if [[ "$NODE_RANK" == 1 ]]; then
    "$PYTHON" -B -m maexp.rl.cluster --wait-head "$MASTER_ADDR" "$RAY_PORT" --timeout "$CLUSTER_TIMEOUT"
    # Keep the worker alive for the job scheduler; Ctrl-C stops only this node's runtime.
    exec "${START[@]}" --address="$RAY_ADDRESS"
fi

# Ray --block owns its children and cleans them up on termination. Do not run
# broad `ray stop`, which would kill unrelated Ray jobs on the same host.
RAY_SESSION_DIR="$(mktemp -d /tmp/maexp-ray-XXXXXX)"
"${START[@]}" --head --port="$RAY_PORT" --include-dashboard=false --temp-dir="$RAY_SESSION_DIR" &
RAY_PID=$!
cleanup() {
    kill -TERM "$RAY_PID" 2>/dev/null || true
    wait "$RAY_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$PYTHON" -B -m maexp.rl.cluster --wait-head "$MASTER_ADDR" "$RAY_PORT" --timeout "$CLUSTER_TIMEOUT"
# The runner waits for both idle 8-GPU nodes before invoking native method.fit().
"$PYTHON" -B -m maexp.rl.marllib_runner --config "$CONFIG" "${OVERRIDES[@]}"

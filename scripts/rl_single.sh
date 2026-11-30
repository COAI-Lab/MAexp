#!/usr/bin/env bash
# 原生 MARLlib fit：1 GPU 学习，4 个采样 worker 各 0.25 GPU。
# 使用：bash platform_next/scripts/rl_single.sh
# 检查：bash platform_next/scripts/rl_single.sh --check
# 指定显卡：CUDA_VISIBLE_DEVICES=0,1 bash platform_next/scripts/rl_single.sh
set -euo pipefail
PLATFORM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$PLATFORM_DIR/.venv-rl/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
export PYTHONPATH="$PLATFORM_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
# Native MARLlib owns ray.init(); use Ray's own temp-directory setting.
export RAY_TMPDIR="${RAY_TMPDIR:-/dev/shm}"
exec "$PYTHON" -B -m maexp.rl.marllib_runner \
    --gpu-limit 2 --config "$PLATFORM_DIR/configs/rl/vda2c_maze.yaml" "$@"

# 单节点预训练

从仓库根目录运行，先在 YAML 中配置可用的数据路径及独立输出目录：

```bash
PYTHON=/path/to/pytorch/python NPROC_PER_NODE=8 \
  bash scripts/pretrain_single.sh \
  configs/pretrain/taskexp.yaml
```

默认每节点 8 个进程；单卡可设 `NPROC_PER_NODE=1`，选卡可设 `CUDA_VISIBLE_DEVICES`。
此入口固定 `NNODES=1`，无需设置 `NODE_RANK`、`MASTER_ADDR` 或 `MASTER_PORT`。
启动前检查配置及可见 GPU，单进程准备数据索引，然后以 `torchrun --standalone` 启动训练。
有效 batch = 每卡 batch_size × accumulation_steps × NPROC_PER_NODE。

脚本可从任意目录调用，配置参数相对当前工作目录；YAML 内路径相对 YAML 所在目录解析。
省略 YAML 时使用 `taskexp.yaml`。
外层为 sh 时使用 `set -eu`，再显式 `bash` 调用本脚本；外层为 Bash 时可使用 `set -euo pipefail`。

多节点入口见 [多节点训练](launch_multi_node.md)；两个推荐脚本各自包含完整启动逻辑，旧入口保留兼容转发。

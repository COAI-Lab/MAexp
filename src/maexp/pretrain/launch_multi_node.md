# 多节点预训练

所有节点需要相同的代码、PyTorch 环境、训练配置和数据挂载路径，使用相同的输出目录。
默认两个节点、每节点 8 个进程；省略 YAML 时使用 `taskexp.yaml`。

从仓库根目录在每个节点执行，节点 0 设置 `NODE_RANK=0`，节点 1 改为 `NODE_RANK=1`：

```bash
PYTHON=/path/to/pytorch/python NNODES=2 NPROC_PER_NODE=8 \
  NODE_RANK=0 MASTER_ADDR=192.0.2.10 MASTER_PORT=29500 \
  bash scripts/pretrain_multi.sh \
  configs/pretrain/taskexp.yaml
```

将示例 IP 替换为节点 0 可达的内网地址；所有节点的 `MASTER_ADDR` 和 `MASTER_PORT` 必须一致。
总进程数 = NNODES × NPROC_PER_NODE；有效 batch 还需乘以每卡 batch_size 和 accumulation_steps。
此入口要求 `NNODES>=2`，不使用 `--standalone`。数据索引准备流程由各 rank 协调，完成后才进入训练通信。

在 DLC 中可显式设置 `NNODES="${WORLD_SIZE:?}"`、`NODE_RANK="${RANK:?}"`，沿用平台注入的主节点地址和端口。
提交时核对 `Settings.Shell`：外层 sh 使用 `set -eu`，Bash 可使用 `set -euo pipefail`；两者均以 `bash` 调用启动脚本。
提交后通过 GetJob 回读 Shell，并保存启动命令。此文档不提交 DLC 任务。

单节点入口见 [单节点训练](launch_single_node.md)；两个推荐脚本各自包含完整启动逻辑，旧入口保留兼容转发。

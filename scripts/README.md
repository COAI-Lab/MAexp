# 启动入口

以下命令从 `platform_next/` 执行。所有推荐脚本支持 `--config YAML`、`--check`；配置可传绝对路径，从其他工作目录调用也可使用。去掉 `--check` 才会实际运行。

```bash
# 采集与评测：默认使用 .venv/bin/python，可通过 PYTHON 覆盖。
bash scripts/collect.sh --config configs/collection/maze.yaml --check
bash scripts/evaluate.sh --config configs/evaluation/indoor/vit_crossatt.yaml --check
bash scripts/evaluate.sh --config configs/evaluation/outdoor/vit_crossatt.yaml --check

# 预训练：PYTHON 选择含 PyTorch 的环境；NPROC_PER_NODE 默认 8。
PYTHON=.venv/bin/python bash scripts/pretrain_single.sh --check
PYTHON=.venv/bin/python bash scripts/pretrain_multi.sh --check

# Maze RL：默认使用 .venv-rl/bin/python，需兼容 MARLlib/Ray。
CUDA_VISIBLE_DEVICES=0,1 bash scripts/rl_single.sh --check

# Mixed RL：两节点各 8 卡；--check 不要求启动 Ray 或提供节点地址。
bash scripts/rl_multi.sh --check
```

预训练两个入口共用 `configs/pretrain/taskexp.yaml`，默认分别为 1×8 GPU 和 2×8 GPU；支持原有的首个位置参数 YAML 写法。两个脚本各自包含完整启动逻辑，`scripts/` 不再保留第三个预训练脚本。统一模板启用独立运行目录：正式训练开始时由 rank 0 生成并同步名称，所有节点写同一目录；每次新运行保存实际配置。`--check` 不创建运行目录。

## 实际启动 mixed RL

两个节点挂载相同路径的数据、代码和权重。分别在每个节点执行一次：

```bash
# 节点 0：8-GPU learner。
NODE_RANK=0 MASTER_ADDR=<节点0可达地址> bash scripts/rl_multi.sh

# 节点 1：8 个一 GPU 采样 worker。
NODE_RANK=1 MASTER_ADDR=<节点0可达地址> bash scripts/rl_multi.sh
```

支持 DLC 的 `RANK` 作为 `NODE_RANK` 的替代；这是 Ray 启动链，不使用 torchrun。预训练多机使用 torchrun，需两端设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR`。详细参数见 [RL 十六卡说明](../docs/rl-16gpu.md) 和 [预训练说明](../src/maexp/pretrain/README.md)。

主入口前台运行，便于直接查看错误；需要后台运行时由调用方使用 `nohup` 或任务调度器。采集统一使用 `scripts/collect.sh`，RL 使用 `scripts/rl_single.sh` 或 `scripts/rl_multi.sh`。`src/maexp/pretrain/launch_*.sh` 保留为预训练兼容转发。

RL 两个入口均支持 `--algorithm` 和 `--init-checkpoint`：

```bash
bash scripts/rl_single.sh --algorithm mappo --init-checkpoint /path/to/best_actor.pt --check
CUDA_VISIBLE_DEVICES=0,1 bash scripts/rl_single.sh --algorithm mappo --init-checkpoint /path/to/best_actor.pt
```

可选算法为 `ippo`、`itrpo`、`mappo`、`matrpo`、`vdppo`、`vda2c`。切换算法时使用对应默认专用参数；如需自定义，编辑 YAML 的 `rl.algorithm` 和 `rl.algorithm_params`。命令行权重路径相对当前工作目录，YAML 权重路径相对 YAML 目录。两节点须传入相同参数。ITRPO/MATRPO 暂只支持 CPU 或一个 learner GPU，十六卡入口会在启动 Ray 前拒绝它们；其余四算法沿用八卡 learner + 八卡采样布局。这里描述资源配置能力，多节点运行仍需在实际集群验收。

后台采集示例（日志路径可自行指定）：

```bash
mkdir -p runs/logs
nohup bash scripts/collect.sh --config configs/collection/maze.yaml > runs/logs/collection.log 2>&1 < /dev/null &
```

后台命令不会阻止重复启动；提交前确认同一采集任务尚未运行，错误和运行进度查看 `runs/logs/collection.log`。

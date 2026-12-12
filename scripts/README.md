# 启动脚本

以下命令从仓库根目录执行。所有入口接受 `--config YAML` 和 `--check`，各任务的 YAML 见 [配置索引](../configs/README.md)。`--check` 检查配置和资源引用，正式运行时去掉该选项。

```bash
bash scripts/collect.sh --config configs/collection/maze.yaml --check
bash scripts/evaluate.sh --config configs/evaluation/maze/voronoi.yaml --check
```

用 `PYTHON` 指定已安装所需依赖的解释器。未设置时，采集和评测使用仓库内的 `.venv/bin/python`，RL 使用 `.venv-rl/bin/python`，预训练使用 `PATH` 中的 `python`。预训练的单机和多机命令见 [TaskExp 预训练](../src/maexp/pretrain/README.md)。

## 强化学习

用 `--algorithm` 选择 `ippo`、`itrpo`、`mappo`、`matrpo`、`vdppo` 或 `vda2c`。ITRPO 和 MATRPO 最多使用 1 张 GPU 进行 learner 更新，可用单机入口。切换算法时默认采用对应算法参数，可在 YAML 中设置 `rl.algorithm` 和 `rl.algorithm_params`。

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/rl_single.sh \
  --algorithm mappo --init-checkpoint /path/to/best_actor.pt
```

`--init-checkpoint` 从预训练 actor 初始化一次新实验，路径相对于当前目录。YAML 中的权重路径相对于 YAML 文件所在目录。

四场景 RL 用 Ray 在两节点运行，每节点 8 张 GPU。两端使用相同的代码、环境、资源挂载路径和启动参数，并将 `MASTER_ADDR` 设为节点 0 的可达地址。按节点执行对应的一行。

```bash
NODE_RANK=0 MASTER_ADDR=192.0.2.10 bash scripts/rl_multi.sh
NODE_RANK=1 MASTER_ADDR=192.0.2.10 bash scripts/rl_multi.sh
```

DLC 可用注入的 `RANK` 代替 `NODE_RANK`。只检查多节点配置时，运行 `bash scripts/rl_multi.sh --check` 即可。

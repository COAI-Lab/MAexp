# MAexp Platform Next

多智能体协同探索平台，支持 **Maze、Random、Room、Dungeon、Indoor、Outdoor** 六类场景，将规划策略、数据采集、预训练、强化学习和固定测试集评测接入同一套仿真环境。

- 规划策略：Voronoi、APF、RRT，配合 DWA 局部控制和可选 A* 路径规划。
- 学习策略：ViT Cross-Attention；支持 IPPO、ITRPO、MAPPO、MATRPO、VDPPO、VDA2C。
- 现有学习模型、训练数据和 RL 接口均按 **3 个智能体**设计。

```mermaid
flowchart LR
    A[规划策略采集数据] --> B[TaskExp 预训练]
    B --> C[MARL 强化学习]
    C --> D[固定测试集评测]
    A --> D
    B --> D
```

| 想做什么 | 配置位置 | 使用说明 |
| --- | --- | --- |
| 评测规划策略或已有权重 | `configs/evaluation/<scene>/<policy>.yaml` | [评测](#评测) |
| 生成预训练数据 | `configs/collection/<scene>.yaml` | [数据采集](#数据采集) |
| 预训练共享 actor | `configs/pretrain/taskexp.yaml` | [预训练](#预训练) |
| 从预训练权重继续 RL 学习 | `configs/rl/` | [强化学习](#强化学习) |

## 安装

先克隆仓库，后续命令均从仓库根目录执行。推荐使用 Linux x86_64；GPU 仿真需要 NVIDIA CUDA 驱动、CUDA Toolkit 的 `nvcc` 和 `g++`。导出视频另需 FFmpeg。

### 完整训练环境

```bash
git clone https://github.com/DuangZhu/MAexp-platform-next.git
cd MAexp-platform-next

conda create -y -n maexp-platform python=3.8.20 pip
conda activate maexp-platform
export PYTHON="$CONDA_PREFIX/bin/python"

# 固定构建工具以兼容 Gym 0.20.0。
"$PYTHON" -m pip install pip==23.1.2 setuptools==65.5.0 wheel==0.38.0
"$PYTHON" -m pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
"$PYTHON" -m pip install -r requirements-train.txt -c constraints-train.txt
"$PYTHON" -m pip install --no-deps --no-build-isolation -e .

"$PYTHON" -m pip check
"$PYTHON" scripts/check_environment.py --cuda
```

训练依赖固定为 Python 3.8、PyTorch 1.9、Ray 1.8、MARLlib 1.0.3，请使用仓库提供的依赖和版本约束文件安装。安装不需要覆盖第三方源码。

**每次激活环境后设置 `PYTHON`**，下面的启动脚本会使用该解释器。可以通过 `--find-links /path/to/wheels` 复用已有 wheel。

### 仅运行 CPU 规划仿真或评测

不需要训练和学习策略时，可只安装基础依赖：

```bash
python -m venv .venv
export PYTHON="$PWD/.venv/bin/python"
"$PYTHON" -m pip install -e .
```

使用 CPU 时，将 YAML 中的 `runtime.simulation_device` 设为 `cpu`；学习策略的推理设备由 `policy.model.device` 单独控制。

## 准备数据与配置

**地图、测试集、采集数据和模型权重需另行准备，不随仓库下载。** 地图与测试集按以下布局放置：

```text
map/<scene>/seen|unseen/
    <map_name>_freespace.npy
    <map_name>_obstacles.npy
    <map_name>_boundary.npy
testset/
    maze_unseen.npz
    indoor_unseen.npz
    outdoor_unseen.npz
    ...
```

每张地图包含空闲区域、障碍和边界三个点云文件；推荐使用 `float32 (N, 3)` 数组，平面地图的 z 坐标为 0。固定测试集 `.npz` 保存地图名称和三车初始状态，格式见 [测试集说明](testset/README.md)。

运行前检查配置中的这些路径：

| 参数 | 用途 |
| --- | --- |
| `environment.map_root` | 地图根目录 |
| `evaluation.testset` | 评测测试集 |
| `policy.model.checkpoint` | 学习策略评测权重 |
| `data.roots` | 预训练采集数据目录列表 |
| `rl.init_checkpoint` | RL 初始化使用的预训练权重 |
| `experiment.output_dir` | 结果输出目录 |

**YAML 中的相对路径以 YAML 所在目录为基准**；命令行路径以当前工作目录为基准。RL 的地图与车辆参数位于 `environment_config` 中。模板中的数据和权重路径需要替换为自己的资源位置。

所有启动入口都支持 `--config YAML` 和 `--check`。先检查配置，再去掉 `--check` 实际运行；检查本身不启动仿真或训练。

多节点运行时，各节点须使用一致的依赖环境，代码、数据和权重应以相同路径可见；在各节点激活环境并设置 `PYTHON` 后再启动。

## 评测

先运行一个规划策略样例。在现有 `configs/evaluation/maze/voronoi.yaml` 中将 `evaluation.max_episodes` 改为 `1`：

```bash
bash scripts/evaluate.sh --config configs/evaluation/maze/voronoi.yaml --check
bash scripts/evaluate.sh --config configs/evaluation/maze/voronoi.yaml
```

将 `max_episodes` 恢复为 `null` 可运行测试集剩余全部回合；`evaluation.start_index` 指定起始回合。

评测学习策略时，在对应 YAML 的 `policy.model.checkpoint` 中填写权重路径：

```bash
bash scripts/evaluate.sh --config configs/evaluation/indoor/vit_crossatt.yaml
bash scripts/evaluate.sh --config configs/evaluation/outdoor/vit_crossatt.yaml
```

支持预训练导出的 `actor.pt` / `best_actor.pt` 和 RL 的 `checkpoint-N` 文件。使用 Tune checkpoint 时保留其 trial 目录中的 `params.json`；`policy.preprocessor.fit_map` 应与权重的训练设置一致。

- 在 `configs/evaluation/<scene>/` 中选择策略；传统策略无需模型权重。
- Indoor 固定测试集为 2000 回合，Outdoor 为 500 回合。
- 默认关闭图片和视频。保存图片设置 `visualization.enabled: true`；导出视频再设置 `visualization.video.enabled: true`，并将 `visualization.video.ffmpeg` 指向可用的 FFmpeg。
- 团队覆盖率严格超过 95% 记为探索成功；碰撞单独统计。覆盖率按地图空闲采样点的已观测比例计算。

## 数据采集

选择场景配置运行，输出目录会打印在终端：

```bash
bash scripts/collect.sh --config configs/collection/maze.yaml --check
bash scripts/collect.sh --config configs/collection/maze.yaml
```

| 场景 | 配置 | 采集策略 |
| --- | --- | --- |
| Maze | `configs/collection/maze.yaml` | Voronoi |
| Random | `configs/collection/random.yaml` | RRT |
| Room | `configs/collection/room.yaml` | RRT |
| Dungeon | `configs/collection/dungeon.yaml` | APF |

修改 `collection.target_saved_episodes` 设置达标回合数，`collection.workers` 设置并行采集进程数。仅通过筛选的回合和目标会保存为训练样本。

## 预训练

在 `configs/pretrain/taskexp.yaml` 中设置 `data.roots`，指向采集产生的 `collect_*` 目录，并按显存调整 `pretrain.batch_size`。

```bash
bash scripts/pretrain_single.sh --config configs/pretrain/taskexp.yaml --check

# 单节点，默认 8 卡；可用 NPROC_PER_NODE 调整进程数。
NPROC_PER_NODE=8 bash scripts/pretrain_single.sh --config configs/pretrain/taskexp.yaml
```

采集仍在进行时，可先固定已完成回合的数据范围，再将 `data.roots` 指向快照内的 `collect_*` 子目录：

```bash
"$PYTHON" -m maexp.data.snapshot --roots /path/to/collect_run \
  --output runs/data_snapshots/my_dataset
```

快照通过链接引用原始样本，需保留原始采集目录。预训练启动时自动准备样本索引。

双节点各 8 卡时，在两个节点分别执行以下命令，将 `NODE0_IP` 替换为节点 0 的可达地址：

```bash
# 节点 0
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0 MASTER_ADDR=NODE0_IP \
  bash scripts/pretrain_multi.sh --config configs/pretrain/taskexp.yaml
# 节点 1
NNODES=2 NPROC_PER_NODE=8 NODE_RANK=1 MASTER_ADDR=NODE0_IP \
  bash scripts/pretrain_multi.sh --config configs/pretrain/taskexp.yaml
```

`actor.pt` 和 `best_actor.pt` 可直接用于评测或 RL 初始化。恢复预训练设置 `pretrain.resume` 为完整的 `last.pt` 或周期 checkpoint，并保持数据、训练参数和进程规模一致；更换数据或规模时使用 `pretrain.init_checkpoint` 开始新训练。

## 强化学习

六种算法共用 ViT Cross-Attention actor，保留通信机制；IPPO/ITRPO 使用局部 critic，MAPPO/MATRPO 使用集中式 critic，VDPPO/VDA2C 使用价值混合。

### 单机两卡：Maze

一张 GPU 用于学习，另一张供四个采样 worker 共享。通过 `--algorithm` 选择算法，通过 `--init-checkpoint` 指定预训练权重：

```bash
bash scripts/rl_single.sh --algorithm mappo --init-checkpoint /path/to/best_actor.pt --check
CUDA_VISIBLE_DEVICES=0,1 bash scripts/rl_single.sh \
  --algorithm mappo --init-checkpoint /path/to/best_actor.pt
```

可选名称为 `ippo`、`itrpo`、`mappo`、`matrpo`、`vdppo`、`vda2c`。自定义参数在 YAML 的 `rl.algorithm`、`rl.algorithm_params` 中设置；修改场景环境使用 [Maze 配置](configs/rl/vda2c_maze.yaml)。

### 双节点十六卡：Mixed

[Mixed 配置](configs/rl/vda2c_mixed.yaml) 在 Maze、Random、Room、Dungeon 场景间采样。一节点的 8 张 GPU 用于学习，另一节点的 8 张 GPU 用于采样。两个节点需使用相同配置，并能访问相同路径的代码、数据与权重：

```bash
# 节点 0；将 NODE0_IP 替换为可达地址。
NODE_RANK=0 MASTER_ADDR=NODE0_IP bash scripts/rl_multi.sh \
  --algorithm mappo --init-checkpoint /path/to/best_actor.pt
# 节点 1
NODE_RANK=1 MASTER_ADDR=NODE0_IP bash scripts/rl_multi.sh \
  --algorithm mappo --init-checkpoint /path/to/best_actor.pt
```

**ITRPO/MATRPO 的 GPU 训练仅支持一个 learner GPU，请使用单机两卡入口。** 十六卡配置适用于 IPPO/MAPPO/VDPPO/VDA2C。

RL 入口创建新实验，`rl.resume` 必须为 `null`；`--init-checkpoint` 只初始化 actor，不恢复 RL 优化器。

## 查看结果

结果保存到 `experiment.output_dir` 指定的位置，每次运行的实际目录会打印在终端。

| 任务 | 主要产物 |
| --- | --- |
| 评测 | `summary.json` 汇总覆盖率和成功率，`episodes.jsonl` 保存逐回合指标 |
| 采集 | `episodes/*/step_*.npz` 样本、`maps/*/GT.npz` 地图监督与采集统计 |
| 预训练 | `metrics.jsonl`、`last.pt`、周期 checkpoint、`actor.pt`、`best_actor.pt` |
| RL | Tune checkpoint、`params.json`、`result.json`、`progress.csv`、TensorBoard 日志 |

## 更多说明与许可

- [配置索引](configs/README.md)
- [启动脚本说明](scripts/README.md)
- [TaskExp 预训练说明](src/maexp/pretrain/README.md)
- [测试集格式](testset/README.md)

项目自有代码使用 [MIT License](LICENSE)；第三方代码的许可与归属保留在 [LICENSES/](LICENSES/)。

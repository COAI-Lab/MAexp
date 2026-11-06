# MAexp Platform Next：多智能体协同探索实验平台

`platform_next` 是从 MAexp 拆分出的独立实验平台，用来研究：**多辆机器人在局部感知和有限通信条件下，如何协作探索未知环境。** 机器人需要逐步发现可通行区域与障碍、选择探索目标，并通过车辆运动控制完成探索；平台负责仿真、数据记录和实验评测。

这里把规划算法与学习策略接入同一套环境和控制接口，支持从传统规划基线到数据采集、预训练、强化学习及评测的完整流程：

```mermaid
flowchart LR
    A[点云地图与多车仿真] --> B[Voronoi / APF / RRT 探索]
    B --> C[采集探索历史与目标标签]
    C --> D[TaskExp 预训练共享 actor]
    D --> E[VDA2C 在线强化学习]
    B --> F[固定测试集评测]
    D --> F
    E --> F
```

**阅读范围：**本仓库对应原 MAexp 工作区的 `platform_next/`，Python 包位于 `src/maexp/`，通过 YAML 选择实验组件。原平台的安装与使用见 [MAexp 仓库](https://github.com/DuangZhu/MAexp)。

仓库只保存源码、测试、配置和文档。虚拟环境、`runs/`、`checkpoints/`、数据和模型权重不提交到 Git。独立克隆后需自行准备地图、测试集、训练数据及权重，并修改 YAML 中的资源路径；现有示例保留原实验工作区的路径。后文的 `platform_next/` 指本仓库根目录，历史实验记录中的 MAexp 根目录命令需按本机布局调整。

## 能用它做什么

| 任务 | 当前实现 | 主要入口 |
| --- | --- | --- |
| 观察一次多车探索 | 地图加载、车辆运动、感知、碰撞、奖励、覆盖率、逐步图像及可选视频 | [单回合 runner](src/maexp/runners/simulation.py) |
| 比较传统探索策略 | Voronoi、APF、RRT 选择探索目标，DWA 执行控制，可选 A* 导航 | [策略工厂](src/maexp/policies/factory.py) |
| 批量采集训练数据 | 多地图、多回合采集，可按达标回合数补采，支持多进程 | [批量 runner](src/maexp/runners/batch.py)、[采集器](src/maexp/data/collection.py) |
| 离线预训练 | 用规划目标和地图监督训练 ViT cross-attention actor，导出可评测权重 | [预训练循环](src/maexp/pretrain/taskexp.py) |
| 在线强化学习 | MARLlib VDA2C，共享 actor、集中式价值混合，复用新平台环境与 DWA | [RL 入口](src/maexp/rl/marllib_runner.py) |
| 固定测试集评测 | 按指定地图和初态评测，记录覆盖率、奖励、路径长度、碰撞及结束原因 | [测试集加载](src/maexp/runners/evaluation.py) |

仿真支持 `maze`、`random`、`random2`、`random3`、`indoor`、`outdoor` 六类地图目录。基础环境支持配置车辆数量；**现有学习模型与 RL 接入按三车实现**，不能据此假定学习策略支持任意规模集群。

## 先跑一次 CPU 评测

以下命令从本仓库根目录执行。先准备 `map/maze/map70..map79` 的 freespace、obstacles、boundary 三类 `.npy`，以及 `testset/Final_testdata_mazes_test.pt`，并按本机位置修改 YAML 路径。`.pt` 测试集需要 PyTorch，基础仿真仍可只使用 NumPy。

**第一次运行先将 `configs/evaluation/maze/voronoi.yaml` 的 `evaluation.max_episodes` 改为 `1`**；完整测试时恢复为 `null`。

```bash
cd /path/to/MAexp-platform-next
python -m venv .venv
.venv/bin/python -m pip install -e '.[learning]'
.venv/bin/python -m maexp --config configs/evaluation/maze/voronoi.yaml
```

该配置在 CPU 上使用三车、360 束 raycast_2d、Voronoi 和原始 DWA，每回合最多 600 个物理步，地图与初态来自固定测试集。默认关闭图片与视频，先查看输出目录的 `summary.json` 和 `episodes.jsonl`。地图是有限数值平面点云 `(N,2)` 或 `(N,3)`，三维数据要求 z=0；地图、测试集不随安装自动生成。

**YAML 内的资源路径相对 YAML 所在目录解析**，包括地图、输出目录、测试集和权重。也可从其他工作目录启动并传入配置的绝对路径。后文命令除另有说明外仍从 `platform_next/` 执行。

## 一次探索怎样运行

探索策略决定“去哪里”，全局规划器决定“怎样绕到那里”，局部规划器决定“此刻怎样开车”。普通仿真、批量评测与采集共用以下执行链：

```mermaid
flowchart TD
    E[ExplorationEnv：车辆、地图与传感器] --> O[当前观测：点云、自身状态、通信关系]
    O --> P[policy 内部预处理：历史地图与模型输入]
    P --> G[探索策略：输出世界坐标目标]
    G --> A[可选 A*：路径与途经点]
    G --> L[DWA：局部避障与控制采样]
    A --> L
    O --> L
    L --> C[加速度、转向角]
    C --> E
```

具体调度在 [run_simulation](src/maexp/runners/simulation.py)：先 `env.reset()`，再 `policy.act(observation)`；有 A* 时生成途经点，DWA 根据当前观测与目标产生控制，最后调用 `env.step(controls)`。每个物理步之后更新观测、统计和日志，未结束时再请求决策。策略可缓存目标，因此每步调用 `act()` 不等于每步重新选点。

| 层次 | 负责什么 | 对应代码 |
| --- | --- | --- |
| 环境与任务 | 同步推进车辆、检测碰撞、产生量测、计算奖励与结束条件 | [envs/exploration.py](src/maexp/envs/exploration.py) |
| 车辆与感知 | 车辆几何、运动学；legacy 点云感知或二维射线雷达 | [agents/vehicle.py](src/maexp/agents/vehicle.py)、[agents/sensors.py](src/maexp/agents/sensors.py) |
| 观测与决策接口 | `PointCloudObservation`；`PolicyDecision` 的目标/控制、有效掩码与诊断 | [core/observations.py](src/maexp/core/observations.py)、[policies/base.py](src/maexp/policies/base.py) |
| 策略内部预处理 | 累积跨步历史、按通信规则共享信息、生成栅格或模型输入 | [policies/preprocessors/](src/maexp/policies/preprocessors/) |
| 探索决策 | Voronoi/APF/RRT 前沿目标，或 ViT cross-attention 学习目标 | [policies/planning/](src/maexp/policies/planning/)、[policies/learned/](src/maexp/policies/learned/) |
| 全局与局部规划 | A* 输出路径和途经点；DWA 输出加速度与转向角 | [global_planners/astar.py](src/maexp/global_planners/astar.py)、[local_planners/dwa.py](src/maexp/local_planners/dwa.py) |
| 实验组织与展示 | 组装组件、记录产物、批量执行；从调试快照渲染图像 | [runners/](src/maexp/runners/)、[visualization/](src/maexp/visualization/) |

### 观测、历史与真值的边界

环境提供的是**当前量测**：各车世界坐标系的 free/static obstacle/dynamic 点云、自身后轴状态、传感器原点、时间戳和碰撞状态，以及 batch 的物理步、episode 和通信矩阵。状态约定为 `[x, y, speed, heading]`，单位分别为米、米、米/秒、弧度。

跨步地图记忆属于策略内部。传统策略可在通信连通组内融合收到的历史；断连后不再收到其他组的新量测。学习策略保留逐车独立历史，通过通信邻居输入交互。动态车辆点不写入静态地图，DWA 独立维护所需的静态障碍历史。

环境真值用于仿真、覆盖率统计、渲染以及离线 GT 监督，策略决策不读取完整真实占据图。需要注意，`vit_crossatt` 的 `fit_map: true` **使用已知地图边界与分辨率作为几何先验**，将各车已观测历史缩放到模型工作区；它不是无地图尺寸先验的设置。

### 三类目标与时钟

- **探索目标**：policy 输出的最终目的地；采集样本的 `goals` 记录它。
- **导航途经点**：启用 A* 后供 DWA 跟踪的中间点，不等于探索标签。
- **运动控制**：DWA 输出的 `[acceleration, steering_angle]`，驱动车辆执行一个物理步。

物理步长度由 `environment.dt` 决定；策略的 `replan_interval` 按物理步计数，DWA 的预测时长为 `prediction_steps × dt`。RL 的一个决策步包含 `rl.local_steps` 个物理步，不能直接把 RL 步数当作仿真步数比较。

A* 的 `goal_blocked/no_path` 会回传策略，触发失败目标禁选和有限次数重选；无有效目标/途经点时制动。传统策略的失败记忆见 [goal_memory.py](src/maexp/policies/planning/goal_memory.py)。关闭 A* 时没有这条自动失败反馈。

## 用 YAML 选择实验

配置按用途分为四个目录，目录中的文件是可复用模板：

| 目录 | 内容 |
| --- | --- |
| `configs/collection/` | 四场景采集及 Maze 批量采集 |
| `configs/pretrain/` | TaskExp 数据来源、预训练与恢复设置 |
| `configs/rl/` | 原生 MARLlib VDA2C 与独立环境配置 `maze_env.yaml` |
| `configs/evaluation/` | Voronoi、APF、RRT、学习策略的单图及测试集评测 |

统一入口是 `python -m maexp --config CONFIG.yaml`。模式分发见 [__main__.py](src/maexp/__main__.py)，配置校验与路径展开见 [core/config.py](src/maexp/core/config.py)。

| 运行方式 | 配置选择 | 行为 |
| --- | --- | --- |
| 单次仿真 | `experiment.mode: simulate`，无 `collection/evaluation` 块 | 运行一张地图上的一个回合 |
| 数据采集 | `simulate` 加 `collection` 块 | 多地图多回合，筛选并保存训练样本 |
| 批量评测 | `experiment.mode: evaluate` 加 `evaluation` 块 | 按测试集顺序执行；省略 mode 时可由 evaluation 推断 |
| 预训练 | `experiment.mode: pretrain` | 独立 PyTorch 训练循环 |
| 强化学习 | `experiment.mode: train` | MARLlib 原生 `method.fit()` |

`collection` 与 `evaluation` 互斥，**没有 `collect` mode**。预训练和 RL 使用各自的配置解析器，不要求沿用完整仿真 YAML 结构。

仿真配置主要分为 `experiment`（种子、输出）、`environment`（地图、时间步、碰撞、奖励）、`agents`（车辆与传感器）、`policy`（探索策略及预处理）、`global_planner`、`local_planner`、`runtime` 和 `visualization`。建议复制最接近的现有 YAML 修改。

| 想运行的实验 | 配置示例 |
| --- | --- |
| Voronoi：Maze / Random3 / Indoor / Outdoor | [Maze](configs/evaluation/maze/voronoi.yaml)、[Random3](configs/evaluation/random3/voronoi.yaml)、[Indoor](configs/evaluation/indoor/voronoi.yaml)、[Outdoor + A*](configs/evaluation/outdoor/voronoi.yaml) |
| APF | [Maze](configs/evaluation/maze/apf.yaml)、[Random3](configs/evaluation/random3/apf.yaml)、[Outdoor](configs/evaluation/outdoor/apf.yaml) |
| RRT | [Maze](configs/evaluation/maze/rrt.yaml)、[Random3](configs/evaluation/random3/rrt.yaml)、[Outdoor](configs/evaluation/outdoor/rrt.yaml) |
| ViT cross-attention 学习策略 | [Maze 测试集](configs/evaluation/maze/vit_crossatt.yaml)、[Random3 测试集](configs/evaluation/random3/vit_crossatt.yaml)、[Indoor](configs/evaluation/indoor/vit_crossatt.yaml)、[Outdoor](configs/evaluation/outdoor/vit_crossatt.yaml) |
| 小规模数据采集 | [Maze](configs/collection/voronoi_maze_collect.yaml)、[Random3](configs/collection/voronoi_random3_collect.yaml)、[Indoor](configs/collection/voronoi_indoor_collect.yaml)、[Outdoor](configs/collection/voronoi_outdoor_collect.yaml) |
| Maze 训练地图批量采集 | [map0–69，目标 5000 个达标回合](configs/collection/voronoi_maze_0_69_collect_5000_w8.yaml) |
| TaskExp 预训练 | [四来源](configs/pretrain/pretrain_taskexp_four_sources.yaml)、[全量 Maze](configs/pretrain/pretrain_taskexp_maze_all_8gpu.yaml) |
| VDA2C 强化学习 | [Maze 原生 MARLlib](configs/rl/vda2c_maze.yaml) |

**每个 scene + policy 只有一份评测配置。** Maze/Random3 使用固定测试集的全部回合；Indoor/Outdoor 保留现有单图对照。切换权重直接修改同一文件中的 `policy.model.checkpoint`，短测使用 `evaluation.max_episodes`，不再按地图、步数或 checkpoint 编号复制模板。

更换场景时还要核对地图分辨率、车辆尺度、感知量程与 planner 安全间距。传统策略的 `policy.preprocessor.origin/shape/resolution` 是显式工作区，需覆盖量测范围；不能只改地图名。

## 从采集到训练、再到评测

### 1. 用规划策略生成数据

```bash
.venv/bin/python -m maexp --config configs/collection/voronoi_maze_collect.yaml
```

这个小规模配置在 5 张 Maze 地图上各采集一个回合，便于先检查数据。正式采集可设置 `collection.target_saved_episodes`：地图循环采样，未达标回合不计入目标，直到保留足够回合；多进程由 `collection.workers` 控制。

[EpisodeCollector](src/maexp/data/collection.py) 保存每辆车的**独立探索历史、状态、通信关系及最终探索目标**。采集地图使用每图统一的世界坐标画板，数据 `input` 是 `uint8[A,3,X,Y]`：三个通道分别为自身累计空闲区域、累计边界、当前位置与直接通信邻居位置。它没有做模型所需的居中裁剪或缩放。

回合按覆盖率筛选，各车标签再按目标有效性、采样区间起止碰撞与折扣回报筛选，结果写入 `training_mask`。当前精简 schema2 样本保存 10 个字段；地图 GT 每图一份。**最终样本不保存原始点云、完整 transition 或 reward/Return**，无法仅凭样本重新计算回报筛选。字段表和加载示例见 [采集格式与操作参考](docs/experiment-reference.md#单来源多地图数据采集)。

### 2. 固定数据范围并预训练

```text
原始 collect_* → 数据快照 → 样本索引 → TaskExp 预训练 → actor.pt
```

快照固定已发布回合的范围，并通过符号链接引用原始样本；**快照不是备份，需保留原始数据**。训练 YAML 的 `data.roots` 填快照内各个 `collect_*` 子目录。启动脚本自动构建或校验索引，训练时仍按索引读取 NPZ 并预处理，不是提前缓存所有模型张量。

修改数据路径及独立输出目录后，在含 PyTorch 的环境中启动：

```bash
# 将 /path/to/python 替换为含 PyTorch 的解释器。
PYTHON=/path/to/python NPROC_PER_NODE=8 bash src/maexp/pretrain/launch_8gpu.sh \
  configs/pretrain/pretrain_taskexp_four_sources.yaml
```

[CollectionDataset](src/maexp/data/taskexp.py) 执行数据校验、去重、按地图划分与输入转换；[TaskExpModel](src/maexp/models/taskexp.py) 复用 [ViTCrossAttModel](src/maexp/models/vit_crossatt.py)，默认训练目标区域分类、当前位置回归和地图重建，区域内偏移损失默认权重为 0。GT 是训练监督，不作为 actor 输入。多场景训练使用 `fit_map: true`。

`last.pt` 保存完整训练状态；`actor.pt` / `best_actor.pt` 供推理使用。`resume` 要求数据指纹、训练契约和卡数等一致；更换数据后用 `init_checkpoint` 初始化 actor 并开始新训练。完整命令见 [快照与索引流程](docs/experiment-reference.md#从采集到预训练的数据准备流程)，模型与恢复细节见 [预训练说明](src/maexp/pretrain/README.md)。

### 3. 用在线交互继续强化学习

RL 环境适配器 [JointExploration](src/maexp/rl/environment.py) 将网络的 **64 区域分类 + 二维偏移** 解码为世界坐标目标，随后由 DWA 连续执行若干物理步；奖励为这些物理步的环境奖励之和。RL 直接在线采样，不使用采集阶段的回报/覆盖率过滤。

当前集成 MARLlib **VDA2C**，通过 [模型适配](src/maexp/rl/model.py) 和 [环境适配](src/maexp/rl/backend.py) 复用共享 actor，统一由 [原生 `method.fit()` 入口](src/maexp/rl/marllib_runner.py) 训练。配置为 [vda2c_maze.yaml](configs/rl/vda2c_maze.yaml)，引用 [maze_env.yaml](configs/rl/maze_env.yaml)。

```bash
# 在 platform_next/ 内执行。--check 不创建文件，也不启动 Ray 或训练。
bash launch_marllib_vda2c.sh --check
CUDA_VISIBLE_DEVICES=0,1 bash launch_marllib_vda2c.sh
# PYTHON=/path/to/python 可覆盖兼容 MARLlib/Ray 的解释器。
```

每次启动创建新实验，带时间戳的启动副本放入 `runs/configs/`，其中环境和权重引用展开为绝对路径。`--config /path/to/config.yaml` 可指定其他训练模板。默认使用 epoch-40 actor；1 GPU learner、4 个采样 worker 各 0.25 GPU；每次决策 20 个物理步、每回合最多 30 次决策；学习率 `1e-4`、熵系数 `1e-3`。`batch_episode=2` 对应目标批量 60，原生采样取整可能超过该值。

Ray 的 placement group 将 learner 与四个采样 worker 分配到不同 GPU。`gpu_assignment.json` 记录实际分配，全部到齐且隔离时 `verified: true`。入口启动独立 Ray runtime；通过 `RAY_TMPDIR` 指定临时目录（脚本默认 `/dev/shm`）。兼容环境为 MARLlib 1.0.3 / Ray 1.8.0。

每 300 iteration 及结束时由 Tune 保存 checkpoint，结果在新实验目录的 `vda2c_vit_crossatt_maze/` 下，包括 `params.json`、`result.json`、`progress.csv` 和 TensorBoard 日志。当前入口只支持新实验，`rl.resume` 必须为 null；预训练的断点恢复仍由 `pretrain.resume` 配置。详细说明见 [RL 操作参考](docs/experiment-reference.md#marllib-强化学习maze-vda2c)。

#### 统一 DWA

[唯一 DWA 实现](src/maexp/local_planners/dwa.py) 是已验证的原始 `env_v8` 移植版（原名 `legacy_dwa.py`），配置名称统一为 `dwa`：

```yaml
local_planner:
  name: dwa
  params:
    acceleration_samples: 3
    steering_samples: 25
    prediction_steps: 3
    multi_para: 4.0
    obstacle_weight: 100.0
```

预测与评分保留原始候选排列、未限速/未归一化航向的预测、终点车身中心距离和对数障碍惩罚。实际车辆推进由环境负责；无有效目标时制动，碰撞车辆不再控制。障碍来自已测静态历史与当前动态点云。可选 A* 负责路径点切换及障碍膨胀，DWA 接收其当前路径目标。各场景配置保留原有的候选采样数、预测步数和障碍权重；不再使用 `speed_limit`、`safety_margin`、`clearance_distance`、`goal_tolerance` 这些被删除实现的参数。原有 A* 安全余量已迁入 `global_planner.params.obstacle_inflation_radius`。

RL 每个完整回合结束时打印 `event: rl_episode_end` JSON，包含采样/评估阶段、worker、地图、覆盖率、奖励、步数、碰撞数与结束原因。

### 4. 学习策略与规划策略统一评测

所有策略通过同一条 `python -m maexp --config ...` 入口运行。固定测试集共用 `run_batch → run_simulation`，使用同一地图映射、初态、seed 规则和指标归约。学习策略只在模型加载和目标生成处不同，没有独立的学习评测循环。

```text
configs/evaluation/
├── maze/       # voronoi.yaml / apf.yaml / rrt.yaml / vit_crossatt.yaml
├── random3/    # voronoi.yaml / apf.yaml / rrt.yaml / vit_crossatt.yaml
├── indoor/     # voronoi.yaml / vit_crossatt.yaml
└── outdoor/    # voronoi.yaml / apf.yaml / rrt.yaml / vit_crossatt.yaml
```

[当前 Maze 学习评测 YAML](configs/evaluation/maze/vit_crossatt.yaml) 默认直接引用MARLlib `checkpoint-9900`，`fit_map: true`。无需先手动导出 actor；原生 Tune checkpoint 文件或其 `checkpoint_N/` 目录、历史 RLlib checkpoint、原生 actor `.pt` 和预训练 `.pt` 均沿用统一权重加载器。Tune 的 `params.json` 从 trial 目录读取，`actor.` 前缀在内存中转换；所有 actor 参数严格加载。多个 checkpoint 的 trial 根目录不会自动选择“最新”权重。

```bash
# 从本仓库根目录运行，选择已具备 PyTorch 的解释器。
PYTHONPATH=src .venv-rl/bin/python -m maexp --config configs/evaluation/maze/vit_crossatt.yaml
PYTHONPATH=src .venv-rl/bin/python -m maexp --config configs/evaluation/maze/voronoi.yaml
PYTHONPATH=src .venv-rl/bin/python -m maexp --config configs/evaluation/random3/apf.yaml
```

| 公共条件 | Maze | Random3 |
| --- | --- | --- |
| 固定测试集 | Final_testdata_mazes_test.pt，map70–79 | Final_testdata_randoms_test.pt，map71–80 |
| 基础 seed | 4，回合 seed = 4 + 测试集索引 | 同左 |
| 物理预算 / 策略周期 | 600 步 / 规划15步、学习20步 | 900 步 / 30 步 |
| 车辆速度 / 雷达范围 / 通信范围 | 8 / 10 / 800 m | 6 / 12 / 8000 m |
| 传感器 | raycast_2d，360 束，map_points | 同左 |
| DWA | 原始实现，3×25 候选，3 步预测，multi_para=4 | 同左，multi_para=3 |
| 全局规划 / 可视化 | A* 关闭，图片视频默认关闭 | 同左 |

四种策略的环境、车辆、奖励、终止规则、DWA和测试窗口保持一致。按用户指定，Maze规划策略周期为15步，学习策略为20步；600步内分别最多40次和30次决策，因此不属于相同决策次数的比较。规划评测显式设置 `policy.params.async_replan: false`，仅在固定周期更新目标；到达或失效不触发提前重选。策略自己的预处理与通信融合仍属于算法差异；学习模型的 `fit_map` 必须符合权重契约。Random3 使用已有 Random 权重，改用统一射线感知后的性能需要重新评测。这里的统一传感器是本次确定的新对照协议，不声称逐位复现旧平台。

规划参数参考旧平台 `yaml/maze_ft.yaml`、`yaml/random_ft.yaml` 和 `env_v8_ft.py:add_ft_config`。Maze/Random 的 RRT 聚类半径分别为 3/10，扩展距离为 20/30；Voronoi 聚类半径为 15/3；APF 吸引系数为 1/5，智能体排斥系数为 1/10，重复访问惩罚为 5/15。旧 Maze APF 的 `clear_disk:false` 对应 `clear_radius:0`，取消近处前沿排除；直接套用旧半径 15 会过滤 10 米雷达内的目标。Random 的半径保留 10。旧 `clear_disk:true` 对未知地图的修改、随机备用目标细节和旧 RRT 的搜索实现没有重新引入，因此算法实现仍以当前平台为准。

Indoor/Outdoor 保留 Hometown/Boston_2 的单图模式，并把同场景已有策略的公共设置对齐到 Voronoi 场景基线：Indoor 1000 步、不启用 A*；Outdoor 5000 步、启用相同 A*。这两类尚无正式固定测试集模板，可先用共同 seed 比较同一个初态。

每个批量评测的 `metadata.json` 保存 `evaluation_protocol.sha256` 和对应条件，涵盖测试集及地图内容哈希、测试窗口、seed、传感器、车辆、奖励、预算、导航、策略周期及 `async_replan`。协议版本为2，不能与此前未记录该开关的指纹混用。对比时核对指纹对应条件：当前Maze规划与学习的指纹因15/20步周期而不同，其他公共条件应一致；同时检查 `completed/failed`；策略名称和权重不进入公共条件指纹。`episodes.jsonl` 保留每回合覆盖率、奖励、路径和碰撞等指标，汇总仍使用原有统计口径。单图模式继续使用共同的仿真 runner 和原有 summary。

`async_replan` 是事件触发开关，不表示多线程：`false` 时仍每步接收新观测、更新通信关系并融合邻居地图，只在周期到达时选目标；`true` 时允许目标到达、失效或通信合组冲突触发提前分配。批量评测默认 `false`，采集和普通仿真默认 `true`，均可在 YAML 显式覆盖。`configs/evaluation` 的单图模板也显式关闭；`configs/collection` 显式开启。碰撞车辆始终立即停用。A* 自身的路径更新仍由全局规划配置控制；学习策略在 A* 失败时的备用区域重选单独记录为 `navigation_reselection`，不可与固定目标调度混为一谈。Maze/Random 不使用 A*。

第一次验证可在同一 YAML 中设置 `evaluation.max_episodes: 1`，完整评测恢复为 `null`。修改预算或传感器时应同步修改该场景全部对照配置；回归测试会检查这些公共条件是否一致。

## 依赖与 CPU / GPU 分工

| 功能 | 额外要求与计算位置 |
| --- | --- |
| 传统策略 CPU 仿真 | 基础依赖即可；不要求 PyTorch、Ray 或 MARLlib |
| 学习策略与预训练 | 可选安装 `pip install -e '.[learning]'`，提供 PyTorch；具体设备由策略/训练配置指定 |
| CUDA 环境感知 | `runtime.simulation_device: cuda`，要求 `raycast_2d`、CUDA PyTorch、NVIDIA GPU、`nvcc` 与 C++ 编译器；首次使用编译内核 |
| 强化学习 | 单独准备兼容 MARLlib/Ray 的环境，见上一节 |
| MP4 导出 | FFmpeg；仅保存 PNG 时不需要 |

CUDA 环境加速射线、点云可见性、车辆遮挡和碰撞检测，返回 NumPy 观测；运动学、历史合并、奖励、传统探索算法与 DWA 仍在 CPU。`policy.model.device` 控制学习策略推理设备，与环境设备分别配置。**开启 CUDA 感知不表示整个仿真或所有规划都在 GPU 上运行。**

省略传感器配置时使用 `legacy`；`raycast_2d` 提供二维首次命中射线感知，可选 `free_space: map_points` 或 `ray_cells`。前者返回扫到的原地图采样点，后者返回实际穿过的空闲栅格中心，适合稀疏点云地图。具体语义见 [感知说明](docs/experiment-reference.md#选择感知模型)。

## 输出在哪里，怎样读结果

输出位置由 `experiment.output_dir` 决定。仿真、评测与采集会创建带时间及标识的子目录；训练写入配置指定的实验目录。

| 类型 | 关键产物 | 先看什么 |
| --- | --- | --- |
| 仿真 `run_*` | 原始/解析配置、`metadata.json`、`steps.jsonl`、`summary.json`、可选 `frames/` 与视频 | `summary.json` 看终态；图像看轨迹；逐步日志定位目标与控制 |
| 评测 `eval_*` | 批次配置与 metadata、`episodes.jsonl`、实时 `summary.json`；可选 `visualizations/`、`step_logs/` | 每回合覆盖率、累计奖励、路径长度、85%/95% 首达步、碰撞和结束原因 |
| 采集 `collect_*` | 批次配置与 metadata、`episodes.jsonl`、`summary.json`、`episodes/*/step_*.npz`、`maps/*/GT.npz` | 尝试数、达标回合数、样本数和筛选计数 |
| 预训练 | `metrics.jsonl`、`data_manifest.json`、`last.pt`、周期断点、`actor.pt`、`best_actor.pt` | 来源/划分、训练与验证损失、可恢复状态 |
| RL 训练 | 解析配置、版本、GPU 分配；Tune checkpoint、`params.json`、`result.json`、`progress.csv` 与 TensorBoard 日志 | 训练/评估覆盖率与奖励；当前启动入口只支持新实验 |

评测默认不保留逐步控制日志，需要事后排查时设 `evaluation.save_step_logs: true`。仿真逐步日志里的目标属于**刚执行的控制**，`policy.observation_step` 指明该决策使用哪个观测，避免将当前帧与下一次决策混淆。

**覆盖率的定义是归一化后原地图 free 采样点的已观测比例。** 它不是渲染图中空闲格子的比例，也不等于严格的物理面积覆盖率。不同地图采样密度不同，跨场景结果需结合地图与参数解释。

## 开发时从哪里看

```text
platform_next/
├── configs/                 # collection / pretrain / rl / evaluation
├── src/maexp/
│   ├── __main__.py          # 统一 CLI 与运行模式分发
│   ├── core/                # 配置、观测、调试快照等公共契约
│   ├── envs/                # 地图与探索环境
│   ├── agents/              # 车辆、传感器、CUDA 感知内核
│   ├── policies/            # 传统/学习策略与内部预处理
│   ├── global_planners/     # 可选 A*
│   ├── local_planners/      # DWA
│   ├── data/                # 采集格式、快照、预训练数据适配
│   ├── models/              # 共享 ViT actor、TaskExp 模型与权重加载
│   ├── pretrain/            # 索引、预训练循环与 DDP 启动脚本
│   ├── rl/                  # MARLlib 环境/模型/backend 与启动脚本
│   ├── runners/             # 单次仿真、评测、并行采集
│   └── visualization/       # 探索、样本与预训练可视化
├── tests/                   # 环境、规划、数据与训练相关测试
├── docs/experiment-reference.md  # 详细操作与历史参数
├── platform.md              # 设计讨论、迁移验证与历史实验记录
└── pyproject.toml           # 独立 Python 包与依赖
```

增加探索策略时，从 `PolicyDecision`、[策略工厂](src/maexp/policies/factory.py) 和配置校验开始，复用既有观测与 planner 接口；改变模型输入时从 `policies/preprocessors/` 开始。环境统计、可视化与策略内部表示各有归属，新增策略不必修改车辆运动或另写一套评测循环。

基础配置与环境测试可运行：

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_config.py'
.venv/bin/python -m unittest discover -s tests -p 'test_simulation.py'
```

学习、CUDA 和 MARLlib 测试需要相应依赖与设备；RL 专项命令见操作参考。

## 当前边界与进一步阅读

DWA 是有限观测、有限预测下的局部控制器，A* 是二维栅格路径规划器；组合后仍可能碰撞或局部停滞。车辆允许倒车，当前 DWA 没有单独的倒车惩罚。新平台复用原算法思路与部分数值约定，但包含时序、前沿分配和轨迹安全检查等修正，**不承诺与原 MAexp 逐步结果完全一致**。

- [实验操作与参数参考](docs/experiment-reference.md)：保留详细采集格式、快照/索引命令、具体训练参数与恢复方法；其中本机路径和历史批次需按环境替换。
- [TaskExp 预训练说明](src/maexp/pretrain/README.md)：数据契约、模型/损失、分布式训练、权重导出及可视化。
- [设计与验证记录](platform.md)：模块拆分依据、旧平台迁移边界、历史实验与问题排查；历史状态以当前代码和配置为准。

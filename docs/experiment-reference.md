# 实验操作与参数参考

> 本文保留 README 整理前的详细操作、参数解释和历史实验信息，便于复现实验。项目定位与代码导航请先读 [项目首页](../README.md)。文中的本机解释器路径、数据批次、权重、运行结果和数量属于已有实验，不代表新环境自带；当前参数以 `configs/` 与代码为准。除明确说明从 MAexp 根目录执行的命令外，命令工作目录为 `platform_next/`。

一个 YAML 启动仿真、Voronoi / APF / RRT 探索决策和 DWA 局部控制，可选 A* 全局规划，支持 Maze、Random、Indoor、Outdoor 地图，保存逐步探索图并可选合成 MP4。支持固定测试集评测和单来源多地图全局栅格数据采集。环境默认 CPU，raycast_2d 感知可选 CUDA。评测配置已按场景和策略整理，当前对照参数以 README 的统一评测说明为准。

## 运行

安装、外部资源准备和第一次单回合检查见 [README 快速开始](../README.md#先跑一次-cpu-评测)。固定测试集为 `.pt` 时需要带 PyTorch 的解释器。

```bash
# 从本仓库根目录运行；默认配置是完整测试集，短测先设置 max_episodes: 1。
PYTHONPATH=src .venv-rl/bin/python -m maexp --config configs/evaluation/maze/voronoi.yaml
```

评测配置按 `configs/evaluation/<scene>/<policy>.yaml` 组织。Maze/Random3 各提供 Voronoi、APF、RRT、ViT，使用固定测试集；Indoor 提供 Voronoi、ViT，Outdoor 提供四种策略，保留单图模式。各场景内公共环境与导航设置一致，默认不生成图片视频。

地图、数据、权重和输出目录都相对 YAML 所在目录解析，也支持绝对路径。历史实验的真实参数仍保存在对应运行目录的 `config.original.yaml` / `config.resolved.yaml`。

## 配置与产物

[voronoi_maze_map70_raycast_1000.yaml](../configs/evaluation/maze/voronoi.yaml) 包含当前自主探索实验的全部参数：

- `experiment`：实验名、种子、输出根目录；当前模式为 `simulate` 或 `evaluate`。
- `environment`：地图、物理时间步、最大步数、碰撞、通信范围和奖励参数。
- `agents`：数量、初始状态、几何、运动约束和感知设置。
- `policy`：`voronoi` / `apf` / `rrt` 的参数与内部 `preprocessor`；或 `scripted` 的 `[acceleration, steering_angle]`，支持共享或逐智能体控制。
- `local_planner`：`dwa` 的控制采样、预测时域与对数障碍惩罚；直接控制使用 `none`。
- `runtime.simulation_device`：`cpu`（默认）或 `cuda`。CUDA 当前要求 `agents.sensor.name: raycast_2d`，并行计算所有机器人的射线、静态点云可见性、车辆遮挡和碰撞检测；保持原来的 first-hit、边界/拐角与量程规则。地图数据驻留 GPU，返回 NumPy 观测，运动学、历史合并、奖励、Voronoi 和 DWA 仍在 CPU 上。需要 CUDA 版 PyTorch、可用 NVIDIA GPU、PATH 中的 `nvcc` 和 C++ 编译器；首次使用编译随包提供的 `.cu` 内核并缓存到系统临时目录，后续复用。缺失设备/工具链会明确报错，批量采集在进入回合循环前检查。
- `visualization`：图像开关、初始化保存、保存间隔、图层、尺寸和分辨率。

每次运行会创建独立的 `run_<UTC时间>_<标识>` 目录，控制台输出实际位置和运行摘要：

```text
<output_dir>/run_.../
├── config.original.yaml
├── config.resolved.yaml
├── metadata.json           # 软件版本、地图与源码的 SHA-256
├── steps.jsonl             # 当前状态/动作/奖励/覆盖率及执行目标、决策版本、DWA 诊断
├── summary.json
└── frames/worker_000/env_000/episode_000000/
    ├── step_000000.png
    ├── step_000001.png
    └── ...
```

`save_on_reset: true`、`save_every_n_steps: 1` 时，执行 N 个物理步保存 N+1 张图。使用较大保存间隔时，终止帧仍会保存。关闭可视化可以保持相同的状态、动作、奖励和探索率。

全局图显示未知区域、已探索区域、已感知障碍，以及智能体编号、轮廓、朝向、轨迹、目标星标和碰撞标记。标题包含物理步、决策版本和覆盖率。`show_ground_truth: true` 增加明确标识的真实障碍背景。

每个 step 日志和图中的目标属于**刚执行的控制**。`policy.observation_step` 表示这次决策消费的观测步，step 1 的控制使用 step 0 观测；终止时不再生成新决策。无有效目标记录为 `null`，DWA 制动；日志不写入 NaN。

## 模块和迁移边界

`envs/` 管理世界交互与任务；`agents/` 管理实体运动和感知；`policies/` 管理规划/网络决策及其输入整理；`global_planners/` 管理探索目标到路径及途经点；`local_planners/` 管理途经点/目标到运动控制；`visualization/` 读取调试快照；`runners/` 组装并调用组件。

```text
当前世界坐标点云 → policy.preprocessor → policy 决策 → 世界坐标目标
       │                                                  │
       └─────────────────→ DWA local planner ←────────────┘
                                  ↓
                             加速度 / 转向角 → env.step
```

环境只返回当前量测包：`agents` 中每个 `PointCloudObservation` 包含 `(N,3)` 的 free/static obstacle/dynamic 点、自身后轴状态、传感器原点、frame=`world`、时间戳及碰撞标记；batch 还包含物理 step、episode、通信连通矩阵。Maze 的 `z=0`，free 点标签沿用当前模拟感知语义。

跨步累积、通信融合及模型输入构造归 policy。当前 `policies/preprocessors/pointcloud_grid.py` 在 policy 的 `act()` 内调用，`reset()` 清空记忆。连通组内融合已收到的历史；断连后不再接收其他组的新量测。动态机器人点不写入静态地图。后续点云→图像→节点算法可以替换内部处理，继续使用同一平台量测接口。

`policy.preprocessor.origin/shape/resolution` 是显式算法工作区配置，不读取真实地图尺寸。栅格以 `[x,y]` 索引；点落到 `floor((xy-origin)/resolution)`，cell 的世界坐标锚点为 `origin + cell*resolution`。更换地图需调整该工作区，超界观测在处理前明确报错。

Voronoi 在 policy 自有地图上计算已知可通行路径的最短距离，划分可达前沿并分配目标。`replan_interval` 单位是物理步；`async_replan:true` 时提前到达或目标变为障碍也会重规划，`false` 时只在固定周期更新目标。评测默认关闭、采集默认开启；观测和邻居信息两种模式都逐步更新。距离/半径参数单位为米。DWA 自己缓存当前智能体收到的静态障碍，动态点仅用于当前控制；它不读取 policy 栅格、真实地图或环境快照。

覆盖率、奖励、结束条件和 renderer 全局快照属于平台统计，未作为决策输入。当前兼容组合为 `scripted + none` 和 `voronoi/apf/rrt + dwa`；字段拼写、参数类型/范围和组合在启动时验证。

状态为原实现的后轴坐标 `[x, y, speed, heading]`。几何中心在车头方向偏移 `length/2`；原动力学使用 `agent_wide` 作为轴距，当前示例以 `wheelbase=width=1.0` 保留该取值。保留原速度保护规则，可能有一步速度超调；这项行为将在后续模块对齐中单独讨论。

当前车辆允许有符号速度：正值前进，负值倒车。图中的箭头表示车头朝向；负速度时实际运动方向与箭头相反。DWA 的候选控制允许正负速度，评分为目标距离与障碍间距，尚未加入朝向或倒车代价，因此目标在车后或倒车路线更直接时可能持续倒车。行驶方向偏好应在 local planner 中配置，平台保留车辆的实际运动能力；当前尚无 `forward_only` 或倒车惩罚配置。

默认 `legacy` 感知沿用原点云距离与角度遮挡规则，也可以选择下面的 `raycast_2d`。探索奖励保留新增面积、即时重叠与时间成本的结构。新 step 将运动、碰撞、感知、统计统一到当前时刻，初始化探索率显示真实初始感知结果。完整旧平台 episode、旧训练观测格式及 GPU 行为还需后续对照。

P2 修正旧 Voronoi 中的距离索引与等距分区问题，随机 fallback 限制到可达前沿；通信重连后立即重新分配重复目标。DWA 已统一为原始 env_v8 的终点车身中心距离及对数障碍惩罚。

DWA 的 `prediction_steps * environment.dt` 是预测时长，默认 3 步。候选网格按加速度和转向角固定采样；评分使用预测终点车身中心与目标/障碍的距离。算法不筛除整段轨迹上的碰撞候选，车辆实际推进仍遵循环境速度保护规则。

目前支持单地图 `simulate`、固定测试集 `evaluate`、可选 `collection` 全局栅格采集、`pretrain` 预训练及 `train` MARLlib 强化学习。评测与采集共用 batch runner；强化学习入口及其依赖与预训练分开，见下文 MARLlib 章节。隐藏训练 YAML 已只读汇总在 `reference/legacy_training_config.yaml`。

## 选择感知模型

省略 `agents.sensor` 或设置 `agents.sensor.name: legacy` 时，继续使用原模型。新二维雷达的配置为：

```yaml
agents:
  lidar_range: 10.0
  sensor:
    name: raycast_2d
    num_beams: 360
```

`num_beams` 是正整数，默认 360；扫描覆盖完整一周，首束朝世界 +x，角度均匀分布，不随车头旋转。`lidar_range` 是两种模型共用的量程，`occlusion_cosine` 只影响旧模型；`num_beams` 不能用于旧模型。

新模型在初始化时绑定静态地图，每次调用 `observe(position, dynamic_bodies)` 返回当前可见区域，没有历史累积。静态地图的 `obstacles` 和 `boundary` 按 `map_resolution` 表达为占据单元，射线在首次遇到占据单元时停止；穿过墙角也保守地判为阻挡。动态车辆使用实际矩形轮廓计算射线交点，墙后车辆、车后障碍和后方车辆不再直接可见。

默认 `free_space: map_points` 时，`free_points` 是被射线扫到、未越过量程的原地图可通行采样点，`obstacle_points` 是首次命中单元中的原边界采样点，`dynamic_points` 是可见车辆轮廓的实际射线交点。静态点不等于连续几何交点，每个单元仍有地图分辨率带来的离散误差；目前不模拟噪声或扫描时延。

当前 Maze 雷达示例为 [Voronoi map70](../configs/evaluation/maze/voronoi.yaml)：

```bash
.venv/bin/python -m maexp --config configs/evaluation/maze/voronoi.yaml
```

此前 map70/map71 的感知对照与兼容性验证记录见 [platform.md](../platform.md) 第 14 节。更换感知模型直接修改 `agents.sensor` 即可，无需为同一算法与场景保留多份启动文件。

## 可选 A* 全局规划

省略 `global_planner` 或设置 `global_planner: {name: none}`，仍由 DWA 直接跟踪 Voronoi 目标。开启后调用链为 `Voronoi 探索目标 → A* 路径与当前途经点 → DWA 控制`：

```yaml
global_planner:
  name: astar
  params:
    allow_unknown: true
    replan_interval: 20
    lookahead_distance: 5.0
    obstacle_inflation_radius: null
```

`allow_unknown: true` 按本轮确认让未知区域与已知空闲区域具有相同通行代价；`false` 仅允许已知空闲区域。A* 独立累积当前点云，复用显式工作区参数与通信规则，不读取世界地图真值、平台覆盖率或 policy 私有历史。未知区域上的路径是暂定路线，新观测发现障碍时会检查并重规划，不把规划经过的未知格写成 free。

八邻接搜索禁止对角穿越障碍角点。`obstacle_inflation_radius: null` 自动采用 `collision_threshold`；启用车身碰撞时再加后轴至车身最远点半径。显式半径不能小于这个值。栅格膨胀还计入实测障碍点到单元中心的量化误差；连续起终点连接及途经点捷径使用实际已观测障碍点检查间距。A* 给出二维几何路线，车辆的转弯能力与动态障碍仍由 DWA 处理。

目标变化、路径或其连续连接被新障碍阻断、车辆偏离路径，以及达到 `replan_interval` 时都会重规划。`lookahead_distance` 单位为米，至少为工作区分辨率的 `1/sqrt(2)`。A* 路径点切换容差取 `min(policy.params.reached_radius, 工作区分辨率/4)`，DWA 使用统一的目标接口。

探索目标可能靠近膨胀障碍。若精确目标不安全，只允许选择落在原 `reached_radius` 内、扣除 DWA 到达半径及浮点余量后的安全终点；日志同时记录原目标和 `routed_goal`。`goal_blocked/no_path` 会回传探索策略，临时排除失败目标并重新选点；`start_blocked` 保留为当前位置的问题，不禁选目标。最终没有有效途经点时 DWA 制动。这不保证动态避障、运动学可达或避免所有局部停滞。

运行 [Voronoi Boston_2 A* 配置](../configs/evaluation/outdoor/voronoi.yaml)。每步日志的 `policy.goals` 保留探索目标，`global_planner.agents` 记录路径、实际 DWA `waypoint`、`routed_goal`、状态及是否重规划。图中星标是探索目标，点线是 A* 路径，菱形是当前 DWA 途经点。开关对照的历史结果见 [platform.md 第 16 节](../platform.md#16-可选-a-全局规划与-outdoor-对照)。

当前 Outdoor 对照配置均为 Boston_2 5000 步，默认关闭 PNG 和视频；局部控制已统一为原始 env_v8 DWA。完整对照与视频见 [platform.md 第 20 节](../platform.md#20-三种-planning-based-算法-outdoor-同图-5000-步评测)；此前两图 10000 步运行保留在第 17 节的历史记录中。

## 多地图与射线空闲区域

`environment.scene` 支持 `maze/random/random2/random3/indoor/outdoor`，从 `<map_root>/<scene>/<map_name>_{freespace,obstacles,boundary}.npy` 加载。当前保留的 Voronoi 示例：

| 地图类型 | 配置 | 分辨率 |
| --- | --- | --- |
| Random3 | [map71](../configs/evaluation/random3/voronoi.yaml) | 1 m |
| Indoor | [Hometown](../configs/evaluation/indoor/voronoi.yaml) | 0.1 m |
| Outdoor | [Boston_2_map](../configs/evaluation/outdoor/voronoi.yaml) | 1.5 m |

这些配置使用 `agents.sensor.free_space: ray_cells`：空闲点是射线实际经过、且尚未遇到静态障碍或车辆的单元中心。首次命中的静态占据单元也返回其中心，包括只有 `obstacles` 采样而没有 `boundary` 采样的单元。命中单元的中心可能超出量程最多半个单元对角线，是否命中依据射线交点的距离。没有扫描到的位置和墙后区域仍是未知。

这是以给定点云构造的二维占据模型：没有被 `obstacles/boundary` 标记的单元可被射线穿过。它不证明原始点云遗漏的障碍不存在，也不能从“文件没有 free 点”直接认定整片区域为空闲。Outdoor 的 free 采样较稀疏，`ray_cells` 能在实际扫描范围内补出连续空闲单元，避免 policy 只按稀疏 free 采样建图而产生大量断连。

Indoor 加载时识别旧生成器在三个数组首行加入的原点占位，删除这一行并去重；真实原点障碍保留。Outdoor 只去重，不假定其首行是占位。上述处理只作用于内存，不改写原 `.npy`。删除数量记录在 `metadata.json`。

Indoor 的车辆尺寸和运动参数按地图尺度缩小。Outdoor 的障碍点位置不规则，栅格中心与原始点的最大偏移为 `resolution / sqrt(2)`；原有 A* 安全余量已转为显式 `obstacle_inflation_radius`，更换栅格分辨率时需检查膨胀半径。

覆盖率、奖励和终止条件仍按**归一化后原地图 free 采样点的可见比例**统计，图中空闲单元数不是覆盖率分母。不同地图采样密度不同，覆盖率不等于物理面积比例；六张图用于适配验证，不作为严格的跨场景算法排名。

历史六图结果与已知停滞问题见 [platform.md 第 15 节](../platform.md#15-random3--indoor--outdoor-适配与视频)；对应早期汇总图已不在当前工作区。当前采集输入检查图见下方数据采集说明及 platform.md 第 25 节。

## 保存视频与选择打开

安装带 `libx264` 编码器的 FFmpeg，并确保 `ffmpeg` 在 PATH 中，或在配置中指定可执行文件路径。视频配置默认关闭：

```yaml
visualization:
  enabled: true
  save_on_reset: true
  save_every_n_steps: 1
  video:
    enabled: true
    fps: 10.0
    ffmpeg: ffmpeg
    open_on_finish: ask  # ask 或 never
```

例如运行 `.venv/bin/python -m maexp --config configs/evaluation/outdoor/voronoi.yaml`。结束后会在运行目录生成 `exploration.mp4`，PNG 和日志全部保留，摘要包含视频路径。`fps` 表示每秒播放多少张已保存图片；保存间隔不为 1 时，它不等于物理时间的播放速度。视频按物理步编号排序，每张已保存图片恰好出现一次。

在交互终端中，`open_on_finish: ask` 会询问是否打开，只有输入 `y/yes/是/打开` 才尝试调用本机默认播放器；直接回车保留文件。非交互运行不会询问或打开。远程服务器未配置桌面时，可下载 MP4 后本地播放。FFmpeg 缺失会在创建运行目录前报错；编码失败保留 PNG，不发布不完整 MP4。

## 验证

```bash
.venv/bin/python -m unittest discover -s tests
```

测试涵盖基础仿真、配置、点云边界、preprocessor 累积/重置/通信、Voronoi 可达前沿、DWA 原始预测/对数评分/无效目标制动及逐步图像。可视化开关保持决策、控制、轨迹、奖励一致。源码对照测试在原仓库缺失时跳过；其余测试可以独立运行。

## APF 与 RRT 探索策略

现有 Voronoi YAML 可以仅把 `policy.name` 改为 `apf` 或 `rrt`，算法专属参数会补全默认值。三者都输出世界坐标探索目标，搭配 `local_planner.name: dwa`，并支持 `global_planner.name: none` 或 `astar`。RRT 在此处负责选择探索前沿；A* 负责将选定目标转成导航路径。

| 策略 | 选择目标的方法 | 专属参数及默认值 |
| --- | --- | --- |
| `apf` | 前沿簇按大小产生逆 BFS 距离吸引势；叠加同通信组车辆排斥势和访问惩罚，在已知空闲栅格中模拟势场下降 | `k_attract: 1`、`k_agents: 1`、`agent_influence_radius: 10`（米）、`num_iters: 100`、`repeat_penalty: 0.5`、`max_clusters: 16` |
| `rrt` | 有限次随机采样、最近节点选择与树扩展；在未知区域前停下，按信息增益和可达 BFS 距离选择树搜索发现的前沿 | `expand_distance: 5`（米）、`max_iterations: 400`、`frontier_sample_probability: 0.2`、`max_candidates: 32` |

专属参数放在 `policy.params`。公共参数沿用 Voronoi 的 `replan_interval`、`reached_radius`、`clear_radius`、`cluster_radius`、`min_cluster_size`、`utility_radius` 和 `random_goal`；RRT 默认 `min_cluster_size: 1`，其他公共默认值相同。`random_goal: true` 允许搜索失败时，在当前已知可达、超过清除半径的前沿中随机选取备用目标；设为 `false` 可以观察算法本身搜索失败时的制动行为。日志 `policy.diagnostics.search` 记录搜索状态、迭代数、簇/树节点数及 `fallback` 标志。无须修改依赖。

两种新策略复用既有点云栅格、通信融合、前沿工具和目标保持逻辑；不会访问环境真值。它们输出已知可达前沿的栅格中心，RRT 树边也仅在已知空闲区域扩展；这与 A* 的 `allow_unknown: true` 分别控制探索目标发现和导航路径搜索。原 Voronoi 的目标坐标约定不变。三种策略现在均支持下述失败反馈与临时禁选；定期重选目标的机制仍保留。

APF/RRT 的 Maze 配置统一为固定测试集、600 步、无 A*，Random3 为固定测试集、900 步、无 A*；Outdoor 保留 5000 步单图 A* 对照。默认均关闭图片与视频：

```bash
.venv/bin/python -m maexp --config configs/evaluation/maze/apf.yaml
.venv/bin/python -m maexp --config configs/evaluation/maze/rrt.yaml
.venv/bin/python -m maexp --config configs/evaluation/outdoor/apf.yaml
.venv/bin/python -m maexp --config configs/evaluation/outdoor/rrt.yaml
```

视频默认结束后询问是否打开；无交互终端时只保存。短程示例用于验证接入、运动与产物，算法效果应另用多种子、长程实验比较。

## 目标失败反馈与临时禁选

目标禁选属于探索策略的决策记忆，保存在 `policies/planning/goal_memory.py`，每辆车独立记录；车辆 agent 的运动、几何、感知属性不承担这个职责。planner 的接口负责返回原因，runner 负责转交，策略决定如何重新选点：

```text
A* 诊断 → policy.report_navigation_result(observation, decision, statuses)
        → GoalMemory → 过滤前沿目标 → Voronoi / APF / RRT 重新选点 → A*
```

`goal_blocked` 和 `no_path` 使当前失败目标失效；同一个观测内最多额外尝试 4 次，未失败车辆继续保留当前目标。预算耗尽或没有其他候选时制动，在下一物理步继续决策；最后一次失败也会记入禁选。`start_blocked`、无目标、碰撞等状态不会被解释为目标本身不可达。反馈必须匹配当前 episode、观测步、决策版本和目标，过时结果会被忽略。

三种策略共用参数：

```yaml
policy:
  name: apf  # voronoi / apf / rrt
  params:
    goal_rejection_steps: 200  # 正整数；按物理步计算，dt=0.1 时为 20 秒
```

禁选按目标栅格记录，在生成候选、聚类、APF 吸引源和 RRT 候选评分之前过滤，同样约束随机备用目标。它只限制目标选择，不改动空闲/障碍图，不会阻止车辆穿过该空闲位置。禁选到期后允许重新评估，reset / 新 episode 清空；其他车辆更新地图不会立即清掉本车的失败记忆。

`policy.diagnostics.goal_rejections` 记录 `agent_id`、失败目标、`reason`、`observation_step` 和 `excluded_until_step`；`navigation_retries` 表示本次额外规划次数，`goal_retry_exhausted` 表示预算耗尽。最终执行目标、路径和途经点仍由原字段记录。重复选点使用同一份当前观测，不推进物理、不引入真值。

关闭 A* 时不触发自动失败反馈。当前没有增加 DWA 长时间低速反馈，也没有改变定期重选目标的规则，因此其他类型的停滞仍需分别诊断。

## 固定测试集批量评测

当前统一评测协议和配置目录见 [README 的统一评测说明](../README.md#4-学习策略与规划策略统一评测)。每个 `scene + policy` 仅保留一个 YAML，学习策略和规划策略共用 batch/simulation runner、固定测试集、seed、预算和指标。

```bash
PYTHONPATH=src .venv-rl/bin/python -m maexp --config configs/evaluation/maze/vit_crossatt.yaml
PYTHONPATH=src .venv-rl/bin/python -m maexp --config configs/evaluation/random3/rrt.yaml
```

Maze 默认 600 步、规划15步/学习20步策略周期，Random3 默认 900 步、30 步策略周期。两者均使用 raycast_2d/map_points 与原始 DWA，不启用 A*。`evaluation.max_episodes: null` 遍历完整测试集，短测可在同一文件中设置为 1。原生 MARLlib checkpoint 可直接填入 `policy.model.checkpoint`，其 trial 目录需要保留 `params.json`；旧 `.pt` actor 仍可使用。

产物为批次配置、`metadata.json`、`episodes.jsonl`、`summary.json`，图片/视频和逐步日志按需开启。比较运行前检查 `metadata.evaluation_protocol.sha256` 是否一致，且检查失败回合数量。旧实验结果保留在原 runs 目录，不会被本轮配置整理覆盖。

## 单来源多地图数据采集

在原自主探索 YAML 中加入 collection 块即可；无须更改 planner，也不新增 collect mode。collection/evaluation 互斥，无这两个块时运行单次仿真。旧 experiment.mode:evaluate 保持兼容，省略 mode 而提供 evaluation 块时自动推断评测。

```yaml
collection:
  map_names: [map70, map71]  # 可省略，默认 environment.map_name
  episodes_per_map: 1
  sample_every_n_steps: 20
  gamma: 0.6
  min_episode_coverage: 0.55
  min_return: -100.0
  preview_samples: 1
```

多地图需 agents.initial_states:null，同一个 scene/map_root 共用全部仿真参数。四份验证配置分别为 configs/collection/voronoi_{maze,random3,indoor,outdoor}_collect.yaml；每份选 5 张地图、最多 1000 步、无逐步图片/视频。为检查早期数据，这些验证配置的 min_episode_coverage 为 0，正式采集默认 .55。

```bash
.venv/bin/python -m maexp --config configs/collection/voronoi_maze_collect.yaml
```

要在 Maze `map0`–`map69` 上累计1000个达标回合，使用 `configs/collection/voronoi_maze_0_69_collect_1000.yaml`。设置 `collection.target_saved_episodes: 1000` 后按地图列表循环，以 `experiment.seed + 尝试编号` 生成新初态；覆盖率未达标、没有可保存样本或执行失败的回合不计入目标，达到目标自动退出。不设此字段时仍按 `episodes_per_map` 固定次数运行。

后台启动：在 `platform_next` 下执行 `.venv/bin/python launch_collection.py`。启动器仅在终端显示 PID，不生成 `current_launcher.json`、`launcher_*.json` 或 `launcher_*.log`；子进程终端输出丢弃。查看各批次内的 `summary.json` 和 `episodes.jsonl` 获取进度及回合记录。直接执行 `.venv/bin/python -m maexp --config configs/collection/voronoi_maze_0_69_collect_1000.yaml` 可在前台查看实时输出。

`collection.workers` 设置并行回合进程数（默认1，该正式采集配置为4）。使用 spawn 创建独立环境，worker 各用一个 CPU 计算线程，CUDA 模式共享所选 GPU；每个回合先写独立临时目录，主进程校验并归入正式批次，独占更新地图 GT、metadata、episodes.jsonl 和 summary.json。回合编号和种子由主进程统一分配；日志按完成顺序记录，可能不按编号排列。临近目标时将“已保留回合 + 在途回合”限制在目标数量以内，最终不会超额。普通回合失败继续补采，CUDA 故障、worker 意外退出或元数据冲突会停止批次。SIGTERM/Ctrl-C 会等当前归并和日志记账完成后回收 worker 并标记 stopped，已汇总数据保留，未完成的临时回合清理；不支持自动续采。新旧模式的最终样本布局相同，现有数据适配器可直接读取。并发只用于 collection，evaluation 仍逐回合运行。

该配置使用 CUDA raycast 环境、每回合最多600个物理步（`local_step=15 × max_global_step=40`），目标重规划和样本采集间隔均为15步，`dt=0.1`。Voronoi 也可能在到达目标或失效时提前重规划，因此600步表示40个15步区间，不强制恰好决策40次。车辆 `max_speed` 为8.0 m/s；DWA 使用原始评分，保留该采集模板的采样数、预测步数及障碍权重。只接受覆盖率严格大于92%的回合，输出到 `../pretrain_data` 对应的绝对路径，每回合仅保存终态 PNG；较短的600步预算可能降低达标比例，未达标回合不计入1000个目标。

该配置使用3车，覆盖率大于95%时提前结束。`min_episode_coverage: 0.9200000000000002` 是0.92上方的相邻浮点数，使现有 `>=` 筛选严格要求覆盖率大于92%。奖励和碰撞筛选继续生效。关闭样本预览及初始/中间帧，每回合只在 `visualizations/<episode>/frames/worker_000/env_000/episode_000000/step_<结束步>.png` 保存最终全局探索图，包括未达标回合。

`summary.json` 实时记录 `processed`（尝试数）、`saved_episodes`（达标并保存样本的回合数）、`target_saved_episodes`、`saved_samples` 和 `failed`。目标模式运行时总尝试数未知，`total` 为 null，结束后填写实际尝试数；`metadata.episode_count` 同步记录已处理尝试数。训练适配器只接受已完成目标的批次，跳过其中失败尝试的文件，继续校验普通批次完整性。运行无尝试次数上限；中断后保留已有文件，但未实现自动续采。

数据 schema2 保存 input:uint8[A,3,X,Y]：通道0自身累计空闲区域（0/1），通道1自身累计观测边界（0/1），通道2当前位置（自身2、直接可通信邻居1）。采集历史始终按车独立，不融合其他车；规划侧仍按原配置通信融合。新采集的最终样本只保存下面10个字段。奖励、后续碰撞等中间信息仍用于计算 Return 和筛选 training_mask，完成筛选后不写入最终样本。沿用 policy.preprocessor 的分辨率与栅格对齐；按每张地图边界自动外扩至少1米/侧，向外取整生成共用的 input/GT 画板，不以车辆居中、裁剪或 resize，不保存原始点云。

`episodes/episode_<index>_map<name>/step_<t>.npz`（A 为车辆数，X/Y 为该地图画板尺寸）：

| key | 类型 / 形状 | 内容 |
| --- | --- | --- |
| schema_version | int32 标量 | 数据格式版本，当前为2。 |
| map_name | Unicode 字符串标量 | 地图名，用于关联批次 metadata.maps 和该图 GT。 |
| input | uint8[A,3,X,Y] | 独立观测历史与车辆位置三通道，编码见上文。 |
| states | float32[A,4] | 当前后轴世界坐标状态：[x米, y米, speed米/秒, heading弧度]。 |
| communication_mask | bool[A,A] | 当前直接通信关系；训练据此选择邻居，不能随意融合其他车历史。 |
| collided | bool[A] | 当前采样时刻各车是否已碰撞。 |
| goals | float32[A,2] | 当前最终探索目标的世界坐标 [x米,y米]，不是 A* 途经点。 |
| goal_valid | bool[A] | 对应 goals 是否有效。 |
| step | int64 标量 | 当前物理步编号，用于样本身份和去重。 |
| training_mask | bool[A] | 目标有效、采样区间起止均无碰撞、Return 严格大于 min_return；保留其他车辆上下文。 |

`maps/<name>/GT.npz` 每图一份，仅保存以下4个字段：

| key | 类型 / 形状 | 内容 |
| --- | --- | --- |
| schema_version | int32 标量 | 数据格式版本2。 |
| GT | uint8[X,Y] | 全局真值：0未标注、1空闲、2边界；障碍内部不填充，训练屏蔽未标注静态单元。 |
| origin | float64[2] | 画板原点的世界坐标 [x米,y米]。 |
| resolution | float64 标量 | 每个栅格边长，单位米。 |

`load_sample` 会将 GT、origin、resolution 附加到返回字典，它们不重复存进 step 文件。当前 TaskExp 会重新生成位置通道；仍保留 input 的第三通道，以兼容 schema2 加载器和其他读取方。

最终样本不再保存 dynamic、agent_ids、controls、timestamp、decision_revision、waypoints、waypoint_valid、reward、Return、next_state、next_collided、next_step、next_timestamp、terminated、truncated；不再支持仅凭这些样本事后重算回报筛选或恢复完整 transition。采集过程中临时 .pending 文件仍包含筛选前的中间数据，正常结束后删除。预览仍显示各车地图、状态、目标及 GT；旧文件有 dynamic/next_step 时继续显示动态叠图和区间。

已有文件不会自动改写，历史 schema1/完整 schema2 仍可回读。预训练的数据指纹和严格续训校验保持原规则：同一轨迹的完整与精简样本不可混入同一训练数据集；旧 checkpoint 续训应继续使用原数据。批次 metadata.dataset.sample_fields 明确记录新样本字段列表。

输出为 collect_<UTC>_<id>。批次根目录保留配置、metadata.json、episodes.jsonl 和 summary.json；metadata.json 的 maps 字段集中记录各地图尺寸、坐标、归一化、源文件哈希和 GT 相对路径，dataset 字段记录通道/标签语义。maps/<name>/ 只保存每图一份 GT.npz。episodes/episode_<index>_map<name>/ 内只有 step_<t>.npz 样本，不再生成每回合配置、逐步日志或摘要副本；状态、过滤计数、随机种子和初始状态统一记录在 episodes.jsonl。采集时直接累计与评测相同的统计指标。可选预览放在 previews/<episode>/，仍为 A+1 面板（3车时4张图）；若另开仿真渲染，则集中放在 visualizations/<episode>/。单次仿真保留原生逐步日志与原目录布局；evaluation 采用上节精简布局。回读：

```python
from maexp.data.collection import load_sample
sample = load_sample('/absolute/path/to/collect_.../episodes/episode_000000_mapHometown/step_000000.npz')
inputs, truth = sample['input'], sample['GT']
```

局部裁剪、位置通道数值转换、邻居排列与归一化留给后续适配器；当前原生格式不能直接交给旧 TaskExp 的固定 .pt 加载器。load_sample 兼容历史 run_.../data/samples 布局和 schema1/2，不会自动转换旧数据语义。新样本含 map_name，读取时按批次元数据关联 GT；整个批次移动后仍可读取。当前四类采集配置的输出根目录为 runs/collection_map_canvas_verified；旧批次保留原结构。各地图 map_size_m（物理长宽）、map_bounds、origin、shape、resolution 和 canvas_padding_m 集中记录在批次 metadata.json 的 maps 字段。不同地图的图像长宽可不同，训练组 batch 时由数据适配器补齐或缩放。完整字段和时间契约见 [platform.md 第 8 节](../platform.md#8-p3-原生数据采集与下一步边界)。


完成采集后，按[从采集到预训练的数据准备流程](#从采集到预训练的数据准备流程)创建数据快照、配置数据来源并准备索引，再启动预训练。

## 学习策略权重与评测

[当前 Maze 配置](../configs/evaluation/maze/vit_crossatt.yaml) 默认读取原生 MARLlib checkpoint-9900，采用 raycast_2d、fit_map:true、600 步预算、20 步模型周期与原始 DWA。它与 Maze 的三个规划策略共享固定测试集和公共条件。

[Random3](../configs/evaluation/random3/vit_crossatt.yaml) 使用现有 Random actor，900 步预算、30 步周期、raycast_2d、3 步 DWA 预测、multi_para=3；[Indoor](../configs/evaluation/indoor/vit_crossatt.yaml) 与 [Outdoor](../configs/evaluation/outdoor/vit_crossatt.yaml) 保留 Random 权重及 fit_map:true，并分别与同场景规划配置对齐环境/导航。当前模板均默认 CPU 推理、关闭图片视频，需要加速时可调整 policy.model.device。

权重加载器支持原生 actor/预训练 `.pt`、旧 RLlib checkpoint 及新 MARLlib Tune checkpoint。Tune 的 checkpoint_N 目录或 checkpoint-N 文件需要对应 trial 的 params.json；加载器仅提取受限反序列化支持的权重，不重建 Ray 训练类。新 RL 适配器的 actor. 前缀会规范化，缺失/多余/形状错误的 actor 参数仍严格报错，输入契约 fit_map 必须匹配。

确定性学习策略使用区域 argmax 与连续分布均值，观测转换、邻居通信和目标解码保持现有实现；外部调度、初态、地图选择、物理步进及指标全部复用规划策略的评测框架。运行元数据记录权重/参数哈希和输入契约。历史旧 DWA 与旧传感器的性能记录见 [platform.md](../platform.md)，不能直接代表当前统一协议下的结果。

## TaskExp 预训练（多目录、四来源）

### 从采集到预训练的数据准备流程

全量 Maze 训练采用以下流程：**采集原始数据 → 创建数据快照 → 校验/创建样本索引 → 启动预训练**。快照由用户显式创建；索引准备已集成到 `launch_8gpu.sh`，无需每次手动执行。

| 阶段 / 目录 | 作用 | 保存内容 |
| --- | --- | --- |
| 原始采集 `../pretrain_data/collect_*` | 保存实际训练数据 | NPZ 样本、地图 GT、回合清单和采集元信息 |
| 数据快照 `runs/data_snapshots/<版本>/` | 固定本次训练使用的回合范围 | 清单、元信息副本，以及指向原始 episode 和 maps 的符号链接 |
| 样本索引 `runs/.pretrain_indexes/` | 避免每次启动重新打开全部 NPZ 建立样本列表 | 样本路径、共享元信息、轨迹标识、数据指纹等 |
| 训练输出 `experiment.output_dir` | 保存训练进度与模型 | 配置、指标、完整训练断点及 actor 权重 |

这里的数据准备不会离线生成全部模型输入张量。训练时仍按索引中的路径读取原始 NPZ，解压并执行地图投影、图像转换等预处理。因此，有索引并不意味着训练阶段不再读取原始数据。

### 1. 创建数据快照

以下命令从 **MAexp 项目根目录**运行，为三批已有 Maze 数据创建一个新版本；新增采集批次时，将其完整目录加入 `--roots` 列表。`--workers` 是快照检查并发数，与采集 worker、训练 DataLoader worker 无关。

```bash
cd /mnt/shaohao_zhu_nas_Bzone/code/MAexp

export PYTHON=/mnt/data/cpfs/b5big/lerobot_navigation_data/GG-Nav/outputs/uv_env/pretrain_env/.venv/bin/python
SNAPSHOT_DIR="$PWD/platform_next/runs/data_snapshots/maze_all_$(date -u +%Y%m%dT%H%M%SZ)"

PYTHONPATH="$PWD/platform_next/src" "$PYTHON" -u \
  -m maexp.data.snapshot \
  --roots \
    "$PWD/pretrain_data/collect_20261029T155341Z_25476761" \
    "$PWD/pretrain_data/collect_20261030T155711Z_28e8432d" \
    "$PWD/pretrain_data/collect_20261101T040131Z_7b9354d4" \
  --output "$SNAPSHOT_DIR" \
  --workers 8
```

工具读取 `episodes.jsonl`，只选择状态为 completed 且保存了样本的回合，检查 episode 已发布、没有 `.pending`，并核对 NPZ 数量。它检查发布状态和数量，不替代逐文件内容完整性检查。即使原批次因中断或失败未达到采集目标，也可以为其中已发布的有效回合创建快照；原批次状态不会被改写。

输出目录必须尚不存在。成功结束后生成 `<快照目录>/snapshot.json`，汇总原始来源、各批次快照路径、回合数和样本数；命令报错时不要使用未完成的快照目录。当前已有的 `runs/data_snapshots/maze_all_31686/` 包含 31,686 个有效 episode、1,032,234 个样本；数据范围不变时直接复用，无需重建。

快照不是数据备份，也不会复制全部 NPZ。必须保留其链接的原始采集目录；快照及被引用的样本、地图在索引准备和训练期间应保持不变。

### 2. 配置训练数据来源

以 [pretrain_taskexp_maze_all_8gpu.yaml](../configs/pretrain/pretrain_taskexp_maze_all_8gpu.yaml) 为模板，设置 `data.roots` 为新快照中的**各个 `collect_*` 子目录**，不要只填写快照顶层目录。上一步完成后，在同一个 shell 中运行下面的命令，可以打印需要填写的路径：

```bash
"$PYTHON" - "$SNAPSHOT_DIR/snapshot.json" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    report = json.load(stream)
print('data:')
print('  roots:')
for root in report['roots']:
    print('    - ' + json.dumps(root['snapshot']))
PY
```

仅替换原配置中的 `data.roots`，保留 `fit_map`、`validation_fraction` 等其他字段。新训练还应设置独立的 `experiment.output_dir`；非断点恢复时，该目录必须不存在或为空。

### 3. 准备索引并启动预训练

在 DLC 启动命令中使用以下入口；如果另存了新训练配置，将末尾 YAML 路径替换为新文件。外层命令兼容 `/bin/sh`，训练脚本显式交给 Bash 执行。

```bash
set -eu
cd /mnt/shaohao_zhu_nas_Bzone/code/MAexp
export PYTHON=/mnt/data/cpfs/b5big/lerobot_navigation_data/GG-Nav/outputs/uv_env/pretrain_env/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/maexp-mpl
export NPROC_PER_NODE=8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

exec bash platform_next/src/maexp/pretrain/launch_8gpu.sh \
  platform_next/configs/pretrain/pretrain_taskexp_maze_all_8gpu.yaml
```

启动脚本先校验已有索引，没有可用索引时构建新索引，再启动各训练进程；所有进程完成数据准备后才初始化训练通信组。日志中的 `index_inventory` / `index_inventory_progress` 表示源文件清单校验，`index_build_started` 表示开始重建，`index_ready` 表示索引就绪，`pretrain_started` 表示进入训练。数据、路径或相关加载实现变化时，索引可能需要重新创建。

索引默认位于 `experiment.output_dir` 的父目录下 `.pretrain_indexes/`，文件名自动生成。也可以通过 `pretrain.index_cache` 指定文件，但必须放在训练输出目录之外。当前数据快照、原始数据和索引应一起保留：删除快照或原始数据会使样本路径失效；删除索引后可以重建，但会增加启动时间。

如需在申请训练 GPU 前单独准备索引，可从 MAexp 根目录执行以下命令；该步骤只需 CPU 和数据访问权限，不会开始训练。之后正常启动训练仍会校验并复用索引。

```bash
PYTHONPATH="$PWD/platform_next/src" "$PYTHON" -u \
  -m maexp.pretrain.index \
  --config platform_next/configs/pretrain/pretrain_taskexp_maze_all_8gpu.yaml
```

### 后续追加数据与恢复训练

追加数据时，创建包含“旧批次 + 新批次”的新版本快照，更新训练 YAML 的 `data.roots`，使用新的训练输出目录，再启动训练自动准备新索引。不要覆盖正在使用的旧快照；正在运行的训练不会自动纳入新数据。

`pretrain.resume` 是严格恢复，要求数据指纹及训练契约一致；新增数据或更换快照路径后不能直接沿用原断点恢复。需要用旧权重开始新数据训练时，设置 `resume: null`，通过 `init_checkpoint` 指定兼容的 actor 权重；它只初始化 actor，不恢复旧 decoder、优化器、epoch 或调度进度。目前不支持扩充数据后仍恢复完整训练状态。详细规则见 [预训练说明](../src/maexp/pretrain/README.md)。

### 多来源训练入口

使用 [pretrain_taskexp_four_sources.yaml](../configs/pretrain/pretrain_taskexp_four_sources.yaml) 列出多次采集的 `collect_*` 目录；可混合Maze、Random3、Indoor、Outdoor。数据按地图分组划分，重复回合去重，输入共用现有policy的125²缩放与居中处理。

```bash
# 从platform_next目录运行；PYTHON指向含PyTorch的解释器。
PYTHON=/path/to/python bash src/maexp/pretrain/launch_8gpu.sh configs/pretrain/pretrain_taskexp_four_sources.yaml
```

8卡主脚本位于pretrain代码目录；支持DDP、AMP、梯度累积、断点恢复及actor导出。
`actor.pt`/`best_actor.pt`直接用于现有vit_crossatt评测，`fit_map`须与训练配置一致。
模型/损失/数据格式/恢复规则详见 [pretrain说明](../src/maexp/pretrain/README.md)。

## MARLlib 强化学习：Maze VDA2C

使用 [vda2c_maze.yaml](../configs/rl/vda2c_maze.yaml) 和 [maze_env.yaml](../configs/rl/maze_env.yaml)，统一通过 MARLlib 1.0.3 / Ray 1.8.0 的原生 `method.fit()` 训练。

```bash
# 从 MAexp 根目录执行；PYTHON 可覆盖默认兼容环境。
bash platform_next/launch_marllib_vda2c.sh --check
CUDA_VISIBLE_DEVICES=0,1 bash platform_next/launch_marllib_vda2c.sh
```

| 设置 | 当前模板 |
| --- | --- |
| 初始化 | epoch-40 预训练 actor；critic 和 mixer 新初始化 |
| 资源 | 1 GPU learner；4 workers 各 0.25 GPU，共用另一张 GPU |
| 地图 | 训练 map0–69；评估 map70–79 |
| 环境 | 三车 Maze、CUDA 射线、原始 env_v8 DWA 评分 |
| 时间步 | 20 物理步/决策，最多 30 决策/回合 |
| Batch | batch_episode=2，目标 60 个联合决策步；取整由原生采样流程负责 |
| 优化 | lr=0.0001、entropy_coeff=0.001、gamma=0.99 |
| 保存 | 每 300 iteration 及训练结束时由 Tune 保存 |

每次启动创建独立实验；启动配置副本在 `runs/configs/`，解析后的审计配置和版本在实验目录的 `config.resolved.yaml`、`runtime.json`，GPU 分配在 `gpu_assignment.json`。Tune 子目录保存 checkpoint、`params.json`、`result.json`、`progress.csv`、TensorBoard 日志。启动脚本只支持新实验，`rl.resume` 必须为 null。原生训练不额外导出 `actor.pt` 或生成 `latest.json`；平台学习策略可直接读取 Tune 的 checkpoint_N 目录或 checkpoint-N 文件，并从父 trial 目录读取 params.json，评测时需对齐感知、DWA、`fit_map` 和决策间隔。

兼容处理仅作用于 RL 进程及子进程。临时目录通过 `RAY_TMPDIR` 设置，脚本默认为 `/dev/shm`。

```bash
# 从 MAexp 根目录，在兼容 MARLlib 的解释器下验证接口。
PYTHONPATH=platform_next/src:platform_next/tests platform_next/.venv-rl/bin/python -m unittest \
  test_rl_environment test_rl_model test_marllib_fit
# 可选：会实际启动 Ray 并执行一次 CPU 训练迭代。
MAEXP_TEST_RL=1 PYTHONPATH=platform_next/src:platform_next/tests platform_next/.venv-rl/bin/python -m unittest \
  test_marllib_fit.NativeTrainingTests
```

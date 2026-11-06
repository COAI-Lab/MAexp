# MAexp 新平台：重构共识与进度

> 历史设计与实验记录：2026-11-06 已统一使用原生 MARLlib fit 和原始 env_v8 DWA（现名 `dwa`），配置分为四类。当前入口、路径和参数见 [README](README.md)；本文旧路径和算法对照描述为当时记录。

更新日期：2026-10-19。

本文是共同维护的重构跟进文档。每轮讨论后，将确认的决定、代码证据、待对齐的问题和验证结果更新到对应章节。架构建议与已确认事项分开记录；未经验证的兼容性不写成完成。

第 0–8 节描述当前实现和后续边界，第 9–31 节保留各阶段的讨论、诊断与验证记录。历史章节中的“当前”指对应记录日期，不代表今天的功能范围。部分早期运行产物已不在工作区，保留其数值记录不代表对应图片/视频仍可访问；当前启动入口见 [README 配置表](README.md#运行)。

## 0. 当前完成到哪里

已经完成“单 YAML → 多场景仿真 → 点云观测 → 规划策略 → 可选 A* → DWA → 日志/图像/视频”的运行闭环，并加入固定测试集的批量评测。**P3 已增加原生全局栅格采集与预览，评测/采集共用批量 runner；四场景支持预训练 vit_crossatt，Indoor/Outdoor 配置已对齐原场景参数并开启 A*；评测产物已集中精简；预训练、RL 训练尚未迁移。**

| 能力 | 当前实现 / 验证范围 |
| --- | --- |
| 独立运行 | `maexp-platform` / Python 包 `maexp`；NumPy CPU，基础仿真不依赖旧脚本、Ray、MARLlib 或 PyTorch。 |
| 场景与感知 | Maze、Random、Indoor、Outdoor；`legacy` 与 `raycast_2d` 可选，射线空闲输出支持 `map_points/ray_cells`。 |
| 决策与导航 | Voronoi、APF、RRT 共用观测/决策边界；可选 A*，DWA 执行控制；三算法均接入失败目标禁选和换点。 |
| 学习策略 | vit_crossatt 原生PyTorch actor：120张量完整加载，可跨场景复用权重；独立世界历史→可选按地图边界缩放125²→居中输入→邻居注意力→逆投影世界目标→可选原生世界网格A*→DWA；复用固定测试集评测，见第27、29–31节。 |
| 可观察性 | 独立运行目录、配置快照、源码/地图校验、逐步 JSONL、全局 PNG、可选 MP4。 |
| 批量评测 | `evaluation` 读取 `.pt/.npz` 的明确初始状态及地图 ID，逐组复用原生仿真、实时累计指标；配置/元数据/摘要集中，图片视频同组单目录，逐步日志可选。 |
| 数据采集 | collection 可选块启动共享 batch runner；schema2 独立三通道 + 边界 GT；四场景各 5 图，共保存 915 条联合样本 / 2521 个有效车辆目标标签；采集画板按地图自动外扩。后续采集使用精简目录：episode 仅存样本、GT 每图一份、元数据集中，见第 25–26 节。 |
| 已完成的长运行 | Boston_2 三算法各 5000 步、均无碰撞，Voronoi/APF/RRT 覆盖率分别为 98.05% / 97.14% / 91.94%；证据见第 20 节，不能据此推断跨地图排名。 |
| 最新回归基线 | 学习策略A*接入：Python3.13/PyTorch2.9 与 Python3.8/PyTorch1.9 各187项通过，含真实FFmpeg/ffprobe集成；25项学习策略/缩放/A*回归；四张真实地图各120步完成，无碰撞，见第31节。 |
| 尚未审核的结果 | RRT Maze 的 1000 组测试集评测已在后台启动，并在启动检查时确认首组完成；这里只记录启动事实，未重新跟踪或认定整批完成，见第 22 节。 |

阅读顺序：第 3 节看运行链路、信息边界与失败反馈；第 4 节看实际目录和配置；第 6–8 节看接口状态、限制与下一步验收。

## 1. 目标与已确认事项

| 编号 | 已确认事项 | 来源 |
| --- | --- | --- |
| D01 | 建设适合开源、方便安装和使用的仿真平台，最终覆盖数据采集、预训练、强化学习和评测。 | 用户初始需求 |
| D02 | 保留 MAexp 与 TaskExp 的已有代码，在新目录逐步建设新框架。 | 用户初始需求 |
| D03 | 新平台根目录位于当前 MAexp 仓库的子目录，本文放在该目录内。当前采用名称 `platform_next/`。 | 用户明确要求目录位置；目录名为当前工作名 |
| D04 | 第一阶段优先跑通「仿真环境 → 规划基线 → 数据采集」。 | 用户选择 |
| D05 | 第一阶段的首个示例采用 Maze + Voronoi。 | 用户选择 |
| D06 | 明确拆分仿真环境、智能体、智能体 policy 和 local planner，支持模块化组合。 | 用户补充需求 |
| D07 | 一次实验通过一个 YAML 配置并启动，统一涵盖仿真、采集、预训练或 RL 训练所需参数，包括原本藏在虚拟环境中的 Ray 与算法配置。 | 用户补充需求 |
| D08 | 网络决策策略与规划决策算法全部放在 `policies/`，使用相同的运行侧决策接口。 | 用户明确要求 |
| D09 | 开始实现时优先建设可视化；调试运行每一步保存全局探索图，方便核对行为。 | 用户明确要求 |
| D10 | 原地图位于当前仓库的 `map/`，当前绝对路径为 `/mnt/shaohao_zhu_nas_Bzone/code/MAexp/map`；新平台只读引用。 | 用户提供路径 |
| D11 | 平台向决策模块返回点云观测；将点云整理成算法输入的过程放在 policy 内，作为 preprocessor。 | 用户本轮要求 |
| D12 | 第一版点云使用世界坐标，附带明确的 frame、时间戳和传感器原点。 | 用户选择 |
| D13 | 保留原感知模型作为默认选项，新增可配置选择的 360° 二维射线雷达；静态场景初始化绑定，逐次输入位置与动态几何，返回当前点云。 | 用户确认方案 |
| D14 | 新雷达完成后，在 map70 / map71 上运行探索，并提供固定位置的两模型点云对照，区分量测变化与路线变化。 | 用户要求及本轮执行范围 |
| D15 | 继续使用 Voronoi + DWA 适配 Random、Indoor、Outdoor，每类选择两张现有地图评测；Random 使用 `map/random3`。 | 用户要求及提供的路径 |
| D16 | 加载时清理已确认的 Indoor 首行原点占位及重复点，保留真实原点几何，不改写原地图资源。 | 用户确认的实施方案 |
| D17 | 新雷达增加 `ray_cells` 空闲观测模式：仅输出实际扫描、首个遮挡前的空闲单元；未扫描和墙后保持未知。 | 用户确认的实施方案 |
| D18 | 每步 PNG 可合成 MP4，完成后允许选择是否打开，不自动播放。 | 用户要求 |
| D19 | 在 `global_planners/` 增加可选 A*；未知区域允许通行，按已知空闲区域的相同代价处理。 | 用户要求及明确选择 |
| D20 | 新增 APF、RRT 探索策略，尽量复用现有实现，不扩大框架改动。 | 用户确认算法名称及复用要求 |
| D21 | 三种策略支持排除导航失败目标后改选；按策略侧任务记忆实现，车辆不持有探索目标黑名单。 | 用户授权补充功能；当前实现归属 |
| D22 | 已有算法/场景组合各保留一份启动配置，避免同组合多份参数版本。 | 用户清理要求 |
| D23 | RRT Maze 接入原固定测试集，参数对齐 `yaml/random_ft.yaml`，关闭 A* 和可视化，后台启动并在结果目录落日志，无需持续跟踪。 | 用户要求 |
| D24 | 采集一份 YAML 仅用一种地图来源，可遍历多图；collection/evaluation 配置块选择共享 batch runner。 | 用户修订并授权实现 |
| D25 | 基础数据保留完整世界栅格，不居中/裁剪/缩放，不保存原始点云；网络专用图像在适配层生成，真值独立保存。 | 用户对输入范围与体积的明确要求 |
| D26 | 三通道保存各车独立空闲/边界历史和车辆位置，不预先融合；GT 仅保存空闲和边界，不填充障碍物内部。规划侧融合照常。 | 用户检查样本后明确纠正并授权修改 |
| D27 | metadata 记录各地图物理尺寸；采集画板按当前地图边界外扩1米/侧并栅格取整，独立于规划工作区。 | 用户要求，执行前已说明每侧余量 |
| D28 | collection 的 episode 目录只存样本；地图/格式元数据合并到批次 metadata，GT 仍在 maps 内每图保留一份。 | 用户确认保留 GT 监督，精简重复输出 |
| D29 | 按现有命名和组件边界迁移Maze预训练学习策略，复用输入历史、车辆几何、DWA与runner；完成后后台启动指定Final_testdata_mazes_test.pt评测。 | 用户批准接入计划并授权启动 |

原平台位置：当前仓库 `MAexp/`。预训练参考代码：同级仓库 `../TaskExp/`，当前绝对路径为 `/mnt/shaohao_zhu_nas_Bzone/code/TaskExp`。这些位置用于迁移盘点，不应成为新包运行时的必要目录关系。

## 2. 重构方式

已在 `platform_next/` 内建立可以独立安装和运行的 Python 项目，后续继续增量迁移。每次完成一个可运行的功能闭环，保留对应的配置、示例和验证记录，再继续迁移下一部分。

| 方式 | 优点 | 代价 | 当前选择 |
| --- | --- | --- | --- |
| 当前仓库内独立子目录，逐步迁移 | 方便对照原实现、复用当前版本管理，符合保留旧代码的要求。 | 需要明确新包的依赖和导入边界。 | 已按用户要求采用 |
| 单独的新仓库，逐步迁移 | 发布与依赖管理更独立。 | 初期跨仓库核对与维护更繁琐。 | 可以在新平台稳定后再考虑 |

推进约定：

- 新实现、配置、示例和迁移记录放在新平台根目录；保留原工作区已有的未提交改动。
- 先核对行为与数据语义，再抽取模块。代码中的固定值先判断属于实验设置、算法参数还是隐含假设。
- 原实现作为行为参考。迁移发现的问题单独记录，区分兼容原行为与有意修正。
- 新项目的依赖验证使用独立环境，避免改动原实验环境中的安装包。
- 每个阶段定义可观察的验收结果；尚未迁移的模块保留在路线图中。

## 3. 已实现的整体框架

以下为当前代码的实际职责和调用关系。路径均相对于 `src/maexp/`；采集和训练的扩展位置在第 8 节单列，不混入已实现清单。

| 模块 / 主要文件 | 当前职责 | 边界 |
| --- | --- | --- |
| `core/config.py`、`observations.py`、`types.py` | YAML 校验、点云包、场景快照和共享类型。 | 观测与调试快照是不同接口。 |
| `envs/maps.py`、`exploration.py` | 只读地图、episode、统一物理推进、碰撞、感知调用、通信条件、奖励、覆盖率与终止。 | 不选择探索目标，不做神经网络编码，不写训练数据。 |
| `agents/vehicle.py`、`sensors.py` | 车辆状态/几何、共享积分、两种可选传感器。 | 车辆不持有任务分配或失败目标记忆；sensor 只产生当前量测。 |
| `policies/preprocessors/pointcloud_grid.py` | policy 自有历史栅格、坐标转换、通信组内信息融合。 | 不访问环境地图对象；工作区由配置明确给定。 |
| `policies/planning/`、`policies/base.py`、`policies/factory.py` | Voronoi/APF/RRT 选目标、目标保持/重选、`GoalMemory`；统一 `PolicyDecision`。 | 决定“去哪里”；RRT 在这里是探索目标选择器。 |
| `global_planners/astar.py` | 根据已收到的观测构建导航栅格，搜索路线，输出 DWA 途经点和失败原因。 | 决定“沿哪条几何路径去”；不访问真实占据图。 |
| `local_planners/dwa.py` | 动态窗口采样、轨迹预测、安全检查和有界制动。 | 决定“这一物理步如何控制”；与真实车辆共用积分函数。 |
| `runners/simulation.py` | 创建并 reset 组件、编排决策/导航/控制/环境、转发导航失败、保存运行记录。 | 不实现探索算法或更改感知知识。 |
| `runners/batch.py`、`evaluation.py` | 评测/采集共用串行任务循环；evaluation 保留测试集读取、指标归约与兼容入口。 | YAML 中 collection/evaluation 互斥；没有另建独立 collect runner。 |
| `data/collection.py` | 独立维护观测历史，记录采样区间、筛选、Return、压缩写入/回读。 | 真值只在独立 GT 标签文件中，不回传 policy；不保存原始点云。 |
| `visualization/global_map.py`、`video.py`、`collection.py` | 从独立快照绘图，把已保存帧合成视频。 | 不回写环境或决策，不改变策略随机数序列。 |

```mermaid
flowchart TD
    Y[单 YAML / load_config] --> CLI[maexp 入口]
    CLI -->|simulate| R[simulation runner]
    CLI -->|evaluation 或 collection 配置块| EV[shared batch runner]
    EV -->|固定测试集或同来源地图任务| R
    R -->|可选观测/决策/执行采样| DS[data collector / 全局栅格]
    DS --> NPZ[压缩 NPZ / 独立 GT / 预览]
    R -.-> E[ExplorationEnv]
    E -->|统一调度| A[Vehicle + Sensor]
    A -->|状态 / 当前量测| E
    E -->|当前点云 / 自身状态 / 通信条件| O[只读观测包]
    O --> PP[policy preprocessor / 历史与通信融合]
    PP --> P[Voronoi / APF / RRT]
    O --> LP[learned preprocessor / 独立历史与局部输入]
    LP --> NN[ViT cross-attention / 载入actor权重]
    NN -->|世界坐标探索目标| G
    NN -->|关闭 A* 时直达| L
    P -->|探索目标| G[可选 A*]
    P -->|关闭 A* 时直达| L[DWA]
    O --> G
    O --> L
    G -->|途经点 / 路径| L
    G -->|失败状态经 runner 转发| M[policy GoalMemory]
    M -->|禁选失败目标后重选| P
    G -->|失败状态经 runner 转发| LM[learned policy / 缓存区域禁选与换选]
    LM -->|本轮缓存目标重选| G
    L -->|加速度 / 转向角| E
    E -->|独立调试快照| V[PNG / MP4]
    R -->|单仿真| LOG[steps.jsonl / metadata / summary]
    R -->|评测 / 采集：实时累计指标| EV
    EV --> OUT[批次配置 / metadata / episodes.jsonl / summary]
    R -->|评测可选| DEBUG[step_logs / visualizations]
```

固定控制调试策略 `scripted` 直接输出控制，搭配 `local_planner: none`、`global_planner: none`。目前一个实验选择一种 policy，它联合输出所有智能体的决策；尚未提供逐车混用不同策略的配置。

### 3.1 观测、记忆和真值的归属

`PointCloudObservation` 包含 `agent_id/frame/timestamp/origin/state/free_points/obstacle_points/dynamic_points/collided`。点云是世界坐标 `(N,3)`、平面 `z=0`；batch 包含 `agents/communication_mask/episode/step/timestamp`。观测数组复制后设为只读，避免下游改写平台量测。

**传给 policy 的观测不含完整真实地图、真实覆盖率、平台累积探索图或 `SceneSnapshot`。** 环境内部真值服务于传感器模拟、碰撞、任务计分和调试显示。采集所需 GT 走 data 层独立标签导出边界，普通 policy 仍不能访问。

| 有状态处理 | 谁持有 / 如何更新 |
| --- | --- |
| 当前量测 | sensor 根据传感器位置和动态车身生成；静态场景在初始化绑定，不保存探索历史。 |
| 决策历史 | `PointCloudGridPreprocessor` 每车独立累积；当前通信连通组融合，断连后保留已收到历史，新量测不跨组传播。动态车身点不写入永久静态障碍。 |
| 当前目标及禁选记录 | policy 持有；传统策略的`GoalMemory`按 agent ID、目标栅格和物理步维护到期时间；学习策略保留本轮 logits/参考位置及失败区域，直到下一次定期推理。 |
| 导航历史与路径 | A* 独立维护观测历史与缓存路线；传统策略使用配置的工作区，学习策略使用真实地图边界/分辨率，逐车独立累积；不直接借用 policy 的内部栅格。 |
| 局部障碍缓存 | DWA 持有各车静态量测历史，动态障碍使用当前量测。 |
| episode 生命周期 | runner 在开始时 reset 各组件；policy/preprocessor/导航/局部规划状态不跨 episode 泄漏。 |

传统策略的工作区原点、shape 和 resolution 来自 `policy.preprocessor`，越界点明确报错。学习策略的fit_map及A*从已知地图几何边界/分辨率建立世界历史；地图外传感器舍入带仅在历史适配副本中过滤，保留真实物理状态，A*的越界目标返回失败状态。两者均不使用地图真实占据内容。预处理使用栅格是算法实现选择，后续网络策略仍可用点云、图像或图结构。

### 3.2 运动、感知与一步执行的约定

- 车辆状态为后轴 `[x, y, speed, heading]`，单位为 m、m/s、rad；控制为 `[acceleration, steering_angle]`，单位为 m/s²、rad。传感器位于车身中心：沿 heading 从后轴前移 `length/2`。
- `Vehicle` 与 DWA 预测共用 `integrate_state`。允许负速度，当前没有前进优先或倒车惩罚；图中的朝向箭头表示车头方向，不等于运动方向。
- `legacy` 保留距离/角度遮挡模型；`raycast_2d` 按配置束数扫描 360°，首个静态占据单元或更近动态车身阻挡后停止。静态栅格只在初始化构建；暂不模拟噪声和扫描时延。
- 射线 `map_points` 返回扫到的原地图空闲样本及命中单元内的原边界点；`ray_cells` 返回实际扫过的空闲单元中心和首次静态命中单元中心。因此 Outdoor 缺少原空闲样本的位置可以被扫描确认为空闲，未扫描或墙后仍保持未知。

一次执行的顺序为：观测 `t` → policy 目标 → 可选 A*/失败反馈重试 → DWA 控制 → 环境统一推进到 `t+1` → 碰撞/感知/通信/奖励/终止 → 日志与图像 → 未终止时才产生下一轮决策。日志和图中的目标、路径及途经点属于**刚执行的控制**，并用 `observation_step` 标出其输入观测时刻；reset 的 step 0 只有初始化决策，没有已执行控制。

策略 `replan_interval` 按物理步计数，达到目标、目标变障碍及失败反馈可提前触发；DWA 每个物理步运行。A* 有自己的重规划间隔，并在目标变化、路线被阻挡或偏离路线等情况下提前更新。

### 3.3 三种策略与可选导航

| 组件 | 当前算法及复用 |
| --- | --- |
| Voronoi | 已知空闲区域 BFS，按路径距离给可达前沿分区、聚类和效用分配；通信重连后处理重复目标。无本区候选时可能无目标，目前没有跨区任务接管。 |
| APF | 前沿簇吸引、当前通信组其他活跃车辆排斥、模拟行走重复惩罚，在已知可通行区域内有限步下降选目标。 |
| RRT | 真正的 nearest/steer 随机树，已知空闲边检查、未知前沿终止、可选前沿偏置采样，再按信息与距离挑候选；边检查复用 `segment_is_free`。树不作为 DWA 的全局路线。 |
| 共同生命周期 | APF/RRT 经 `FrontierPolicy` 复用 Voronoi 的 preprocessor/reset/通信组/目标保持逻辑，但替换目标分配器，不经过 Voronoi 分区。 |
| A* | 八邻域、不穿障碍角点、障碍膨胀、连续起终点连接和路径简化；输出路线、实际可导航终点及 lookahead 途经点。 |
| DWA | 在速度/加速度/转角约束下评估预测轨迹的目标距离和障碍间距，无安全候选时制动；`prediction_steps >= 3`。 |

`global_planner.params.allow_unknown: true` 为默认，也是用户已确认的选择：未知区域与已知空闲同代价可通行，但不把未知写成“已观测空闲”。设为 false 则只走已知空闲。A* 使用膨胀栅格和原障碍点检查实际间距；安全替代终点必须落在探索到达半径内，并给 DWA 途经点停止容差留余量。

A* 提供的是当前认知下的几何路径，不保证未知处无障碍，也不保证满足车辆全部运动学/动态避障条件。DWA 保持最终执行安全检查。

### 3.4 失败目标排除闭环

接口为 `policy.report_navigation_result(observation, decision, statuses)`；三种策略均已接入。A* 的 `goal_blocked/no_path` 会使对应目标失效，按 `goal_rejection_steps` 禁选该车的原目标 cell（默认 200 个物理步）。它只禁止把该点作为目标，不把该 cell 改成障碍，也不自动给其他车辆共享禁选。

反馈校验 episode、观测 step、决策 revision 和实际目标，过时反馈不会影响新目标。`start_blocked/no_goal/collided/tracking` 不进入目标黑名单。候选过滤作用于聚类、APF 势场、RRT 候选评分及随机 fallback；原目标 cell 单独保存，避免小数分辨率下 float32 往返改变禁选身份。

runner 在同一观测内允许最多 **4 次额外重选**，不推进物理步、不增加知识，保留未失败车辆的目标；重试耗尽后将失败目标置为无效，由 DWA 制动，后续物理步继续尝试。`goal_rejections/navigation_retries/goal_retry_exhausted` 写入 policy 诊断。没有启用 A* 时，当前没有自动导航失败反馈；DWA 长时间无进展也尚未触发黑名单。

## 4. 当前目录与配置入口

下列是已经存在的主要结构，不包含未来空目录。发行包为 `maexp-platform`，Python 导入名为 `maexp`。

```text
platform_next/
├── platform.md / README.md / pyproject.toml
├── configs/                         # 原规划/采集配置 + vit_crossatt Maze 评测配置
├── reference/legacy_training_config.yaml  # 旧训练配置只读快照
├── plans/                           # 已有阶段实施记录
├── src/maexp/
│   ├── __main__.py                  # 按 collection/evaluation 块分派，否则单次仿真
│   ├── core/                       # config / observations / types
│   ├── envs/                       # maps / exploration
│   ├── agents/                     # vehicle / sensors
│   ├── policies/
│   │   ├── base.py / factory.py / scripted.py
│   │   ├── preprocessors/           # pointcloud_grid / vit_crossatt 局部输入适配
│   │   ├── learned/vit_crossatt.py
│   │   └── planning/               # frontier / voronoi / apf / rrt
│   │       ├── frontier_policy.py  # APF/RRT 共用生命周期
│   │       └── goal_memory.py      # 每车失败目标记忆
│   ├── models/                     # vit_crossatt / checkpoint；可选PyTorch
│   ├── global_planners/astar.py
│   ├── local_planners/dwa.py
│   ├── runners/                    # simulation / batch / evaluation
│   ├── data/collection.py          # 全局栅格、区间回报、筛选、writer/loader
│   └── visualization/              # global_map / video / collection
├── tests/
└── runs/                           # 独立 run/eval 目录，位置由 YAML 指定
```

`data/` 已实现原生采集；`policies/learned/` 和 `models/` 已接入 Maze 网络推理；`pretrain/`、`rl/` 尚未建立。地图只读引用旧 `map/`，没有运行时从旧脚本临时导入算法。新包不依赖 TaskExp 必须位于同级目录。

### 4.1 一个 YAML 启动一次实验

在仓库根目录，以已安装新包的环境运行，例如：

```bash
platform_next/.venv/bin/python -m maexp --config platform_next/configs/voronoi_maze_map70_raycast_1000.yaml
```

当前接受 `experiment.mode: simulate/evaluate`，不增加 collect 模式。有 `collection` 块时沿用 simulate 配置但执行批量采集；有 `evaluation` 块且未写 mode 时推断 evaluate；显式 simulate + evaluation 报错，旧 mode:evaluate 配置兼容。两个块同时出现报错。pretrain/train_rl 尚未实现。

| 已实现配置段 | 生效范围 |
| --- | --- |
| `schema_version` | 当前为 1。 |
| `experiment` | 模式、实验名、种子和输出根目录。 |
| `environment` | 场景、地图目录/名称/分辨率、dt、步数、通信、碰撞、奖励和终止。 |
| `agents` | 数量、vehicle 几何/运动约束、明确初始状态或自动初始化、雷达量程和 sensor。 |
| `policy` | `scripted/voronoi/apf/rrt/vit_crossatt`、所选算法参数及其 preprocessor；学习模型 checkpoint/device。 |
| `global_planner` | `none/astar`；未知通行、重规划周期、lookahead、可选膨胀半径。 |
| `local_planner` | `none/dwa`；采样数、预测步数、速度上限、安全距离、评分权重和目标容差。 |
| `runtime` | 当前仅 `simulation_device: cpu`。 |
| `visualization` | PNG 开关、间隔、图层、画布；video 的开关、帧率、FFmpeg 路径和结束打开选项。 |
| `evaluation` | 固定测试集评测：testset、map_names、start_index 和 max_episodes。 |
| `collection` | 单来源采集：map_names、episodes_per_map、sample_every_n_steps、gamma、min_episode_coverage、min_return、preview_samples。 |

`load_config` 按所选组件补齐默认值，拒绝未知字段、重复 key、错误类型/范围、缺失资源与不兼容组合；相对资源路径以 YAML 所在目录为基准。规划策略要求 DWA，可选 A*；scripted 直接控制要求两个 planner 都为 none。运行保存原始/解析配置，具体数值以 `config.resolved.yaml` 为准。

三种策略的主要参数已暴露：公共目标保持/前沿/聚类/效用/禁选参数，APF 的吸引/排斥/迭代参数，RRT 的扩展距离/迭代/采样偏置/候选数。并非所有内部常数都可配置：例如 runner 的 4 次额外重选、部分效用权重、邻域规则和数值保护仍在实现内。后续只在确有实验需求时新增字段。

| 算法 | 场景 | 当前保留的 YAML | 特别说明 |
| --- | --- | --- | --- |
| scripted | Maze | [visualize_maze.yaml](configs/visualize_maze.yaml) | 固定控制调试。 |
| Voronoi | Maze | [voronoi_maze_map70_raycast_1000.yaml](configs/voronoi_maze_map70_raycast_1000.yaml) | 1000 步，无 A*。 |
| Voronoi | Random3 | [voronoi_random3_map71_1000.yaml](configs/voronoi_random3_map71_1000.yaml) | 实际读取 `map/random3`。 |
| Voronoi | Indoor | [voronoi_indoor_Hometown_1000.yaml](configs/voronoi_indoor_Hometown_1000.yaml) | 使用缩放后的车辆和感知参数。 |
| Voronoi | Outdoor | [voronoi_outdoor_Boston_2_map_astar_5000.yaml](configs/voronoi_outdoor_Boston_2_map_astar_5000.yaml) | A*，5000 步，PNG/视频。 |
| APF | Maze | [apf_maze_map70.yaml](configs/apf_maze_map70.yaml) | 300 步，A*。 |
| APF | Outdoor | [apf_outdoor_Boston_2_map_astar_5000.yaml](configs/apf_outdoor_Boston_2_map_astar_5000.yaml) | A*，5000 步，PNG/视频。 |
| RRT | Maze | [rrt_maze_map70.yaml](configs/rrt_maze_map70.yaml) | 已改为固定测试集 evaluate；名称保留，逐组地图由 test_id 决定；无 A*/图片/视频。 |
| RRT | Outdoor | [rrt_outdoor_Boston_2_map_astar_5000.yaml](configs/rrt_outdoor_Boston_2_map_astar_5000.yaml) | A*，5000 步，PNG/视频。 |

速度要同时看实体 `agents.max_speed` 和 DWA 的 `speed_limit`：目前 Outdoor 三份配置实际控制上限均为 2.5 m/s；RRT Maze 测试集按旧参数为 6 m/s，不存在所有场景统一的单个速度常数。

后续训练配置仍计划统一在同一 YAML，但 `training/runtime.ray` 等字段**目前没有实现**（policy.model 已用于推理权重和设备）；collection 已实现，详见第 8 节。旧 Ray、MARLlib、TaskExp 参数只读盘点见第 4.3、5 节；网络初始化、恢复训练和评测加载的语义需要另行定义，不能由路径名称隐式决定。

### 4.2 可视化、日志与评测产物

单次仿真保存 `config.original.yaml/config.resolved.yaml/metadata.json/steps.jsonl/summary.json`；metadata 记录种子、软件版本、源码及地图 SHA-256、地图归一化信息和覆盖率口径。覆盖率是**归一化后的原 freespace 样本中已被观测的比例**，不是栅格面积占比；`ray_cells` 增加的自由单元不能直接扩充分母。

无桌面 Matplotlib 从 `SceneSnapshot` 绘制未知区域、已探索空闲、观测障碍、车辆/轨迹、探索目标、A* 路线及 DWA 途经点；完整真值背景默认关闭。PNG 路径为 `<run_dir>/frames/worker_000/env_000/episode_000000/step_000000.png`，编号是物理步。开启 reset 保存且间隔为 1 时，N 步得到 N+1 张图；终止帧始终在已启用渲染时保存。开关可视化的轨迹/奖励一致性已验证。

视频复用 PNG，按物理步顺序编码 H.264/yuv420p MP4，支持大于 1000 帧、偶数尺寸补齐和输出原子替换。FFmpeg/libx264 是可选外部依赖，编码器检查在创建运行目录前完成；仅配置允许且交互终端确认后才打开，不自动播放。不开图像/视频时仍保存全部逐步 JSONL。

批量评测在 `<output_dir>/eval_<UTC>_<id>/` 保存批次配置、metadata、`episodes.jsonl`、逐组原子更新的 `summary.json`；不再创建 `episodes/` 副本。metadata 集中记录测试集哈希、地图 ID 映射、各地图归一化/哈希、软件和源码版本、模型权重来源。可视化直接写入 `visualizations/episode_<index>_map<name>/step_<t>.png` 与同目录 `exploration.mp4`；`evaluation.save_step_logs` 默认 false，设 true 时额外写入 `step_logs/<episode>.jsonl`。默认舍弃逐步状态/控制/目标/诊断，保留覆盖率、奖励、路径长度、覆盖率首达步、碰撞及结束原因；可按集中配置、地图/姿态/seed重建单次配置。历史文件不迁移，旧逐步日志汇总函数仍可使用。`.npz` 不需 Torch，`.pt` 按需导入可选 PyTorch 并加载到 CPU。数据字段保持原拼写 `text_set: (N,A,4)`、`test_id: (N,)`（也接受 `(N,1)`），必须显式指定地图名称列表；不随机替换地图或初始状态。seed 为基础种子加原数据集索引。

评测从原生日志计算覆盖率、严格超过 85%/95% 的首次物理步、各车后轴行程、累计奖励及碰撞；未达到阈值记 null，不伪造旧 overlap 指标。单组 ValueError/OSError/RuntimeError 记失败后继续，最后一组也落盘；汇总 `completed` 表示整个窗口处理完毕，还须检查 failed 数，均值/成功率分母为成功执行的组数。当前没有自动断点续跑或并行评测；`start_index/max_episodes` 用于明确选择窗口。

### 4.3 已读取的虚拟环境配置

用户提供的环境为 `/mnt/data/cpfs/b5big/lerobot_navigation_data/GG-Nav/outputs/miniconda3/envs/maexp`，安装的 MARLlib 版本为 `1.0.3`。本轮只读盘点 `marllib/marl/` 下的 11 份配置：Ray、六种当前支持算法，以及 vit/mixer/fc_encoder/cnn_encoder 的参数。

实际值已汇总到 [legacy_training_config.yaml](reference/legacy_training_config.yaml)，并记录原文件 SHA-256。此文件是迁移参考快照，尚不是新平台启动配置。当前实际 `ray.yaml` 中 `num_workers=1`、`evaluation_interval=50`；`vda2c.yaml` 中 `batch_episode=10`、`lr=0.0005`，与 README 示例不同，不能把文档示例当作现有实验的实际配置。

## 5. 初步仓库盘点

本节是旧实现的静态盘点。新平台 P1 的仿真、运动数值对照与可视化证据见第 10 节；尚未执行预训练或 RL 训练。

| 功能 | 原实现入口 | 迁移时关注点 |
| --- | --- | --- |
| 通用场景与 RL 运行 | `../env_v8.py`，904 行 | 环境、编码器、配置、训练与评测入口混合。 |
| 规划基线与数据采集 | `../env_v8_ft.py`，1109 行 | 第一阶段主要参考；环境、目标分配、DWA、标签和保存逻辑混合。 |
| Indoor / Outdoor | `../env_v8_indoor.py`、`../env_v8_outdoor.py`，941 / 970 行 | 与通用版本存在相似实现；需要核对场景差异后统一。 |
| 智能体 | `../env_utils/agent_v5.py`、`../env_utils/agent_ft_v2.py` 等 | 包含状态、几何、运动和感知；不同版本的行为差异需确认。 |
| 高层规划 | `../planning_method/ft_global_goal.py`、`../planning_method/RRT/rrt.py` | 有 Voronoi、APF、RRT 等分支；当前函数会访问环境对象。 |
| 模型与下游策略 | `../model/`、`../model_vit/`、`../bulid_my_model_v2.py` | 需要明确共享网络与 RL 框架接口的边界。 |
| 第三方补丁 | `../modify.py`、`../env_utils/Changed_file/` | 安装流程直接覆盖 MARLlib、Ray、timm 的包文件。 |
| 预训练入口与训练循环 | `../../TaskExp/TaskExp_pretrain.py`、`../../TaskExp/engine_pretrain.py` | 固定版本、设备使用、训练参数和输出路径。 |
| 预训练模型与数据读取 | `../../TaskExp/util/model_cross.py`、`../../TaskExp/util/dataset.py` | 模型结构、样本字段、归一化参数及目录扫描规则。 |

### 已观察到的具体耦合与固定设置

| 编号 | 代码证据 | 重构事项 |
| --- | --- | --- |
| H01 | `env_v8.py:116,302` 的 `reset/step` 接收 encoder，`245,368` 附近在环境内进行编码。 | 明确观测、通信、特征编码边界及运行时权重同步方式。 |
| H02 | `env_v8_ft.py:226` 的 `step()` 在内部串联目标分配、DWA、运动、感知、奖励与终止。 | 将执行编排与各模块职责拆开，保留调用顺序的对照记录。 |
| H03 | `env_v8_ft.py:238,256,257,300` 等使用全局 `env` 或 `env_config`。 | 新组件显式接收所需输入，避免依赖主脚本中的全局对象。 |
| H04 | `env_v8_ft.py:786` 的 `add_ft_config` 根据 YAML 路径中是否含 `maze/random` 选择参数。 | 场景类型与规划参数通过配置字段表达。 |
| H05 | `env_v8_ft.py:1071,1072` 固定输出目录和 `index = 12`；`TaskExp/util/dataset.py:53` 仅扫描目录 `1–10`。 | 核对采集与读取的目录约定；该设置组合会使编号 12 的样本被当前加载器忽略。 |
| H06 | `env_v8_ft.py:929,1045,1096` 设置样本回报阈值、折扣参数和 episode 覆盖率筛选。 | 先记录筛选语义，再迁移到采集配置；不能遗漏这些训练数据条件。 |
| H07 | `env_v8.py:79` 附近将部分观测维度写为固定的 3 个智能体，采集版相应维度使用配置值。 | 核对允许的智能体数量、邻居排序与可变数量支持。 |
| H08 | `env_v8.py:724,871` 及 Indoor / Outdoor 中存在个人绝对路径；TaskExp 入口也有固定数据与输出路径。 | 路径配置化，并定义相对路径的解析基准。 |
| H09 | `model_vit/actor_mae_crossatt_IL.py:107` 起的预训练权重加载块当前被注释。 | 确认需要保留的权重加载机制、参数映射及恢复训练语义。 |
| H10 | `modify.py:28` 起列出对第三方包的覆盖；`requirements.txt` 固定旧版 RL 栈。 | 盘点补丁用途，决定哪些由新适配层接管；依赖升级另设阶段。 |
| H11 | `TaskExp/util/dataset.py:21,22` 固定归一化统计量，读取 `input/label/GT/Return`。 | 数据格式与归一化应有说明及版本，先证明新采集结果能被下游读取。 |
| H12 | `yaml/maze_ft.yaml:4` 当前实际选择 `ft_apf`，注释建议采集时使用 `ft_voronoi`。 | 新示例显式选择已确认的 Voronoi；保留原 YAML。 |
| H13 | 初次盘点未见地图；用户随后提供 `map/`，其中 Maze 有 80 组地图，map70 的 free/obstacle/boundary 点数为 6076/9549/1396。 | P1 已只读接入 map70；可分发的最小地图资源仍待开源发布阶段确认。 |
| H14 | `env_v8.py:763` 起将 YAML 字段摊平并覆盖 argparse；不存在的字段被跳过。 | 保留分层配置并校验所有字段，明确优先级。 |
| H15 | 已安装的 `marllib/marl/__init__.py:43,241,284` 分别加载 Ray 默认值、算法默认值，再合并运行参数。 | 显式传入统一配置，并核对最终后端配置。 |
| H16 | 当前 `ray.yaml` 声明 `num_cpus_per_worker`，已读取的 `run_vd.py:151` 起构造 `run_config` 时未传入它。 | 配置迁移需验证参数实际生效，而非只完成文件汇总。 |
| H17 | 当前 `run_vd.py:173` 附近将恢复权重与 render 配置关联；`scripts/vda2c.py:75` 附近在 restore 时改变学习率。 | 分开网络初始化、恢复训练与评测语义，避免相同路径触发不同运行行为。 |
| H18 | `env_v8_ft.py:621,652,672` 的渲染依赖 Open3D 对象，截图使用个人绝对路径；普通 step 中的 render 调用被注释。 | 新可视化独立读取快照，支持无桌面环境及 YAML 控制的逐步保存。 |

## 6. 接口对齐状态与已知限制

| 议题 | 已实现并核验 | 剩余边界 |
| --- | --- | --- |
| 原实现保留 | 新包独立运行；旧仿真、地图及虚拟环境配置不因迁移而重写。 | 迁移是有意修正后的实现，不声明完整旧 episode 或算法逐位等价。 |
| 地图 | 原 `freespace/obstacles/boundary.npy` 格式，多场景只读加载；内存中清理已确认 Indoor 占位、去重并保留真实原点几何。 | 不对所有场景盲删首行；最小可分发地图资源及发布许可未处理。 |
| Outdoor 空间语义 | `ray_cells` 使原空闲点稀疏区域能被实际扫描确认；A* 可允许未知。 | “没有原始点”不是“已经观测为空闲”；稀疏地图、射线栅格与安全膨胀仍有离散误差。 |
| 状态与动作 | 后轴、车身中心、单位和控制类型明确；真实运动和 DWA 共用积分。 | 有符号速度/倒车保留；未实现前进偏好。 |
| 观测与决策 | 只读当前点云、通信边界、自有历史；`PolicyDecision` 显式区分 goals/controls、values、valid、revision 和 diagnostics。 | Maze vit_crossatt 的局部图、邻居特征和目标解码已明确；其他模型按各自preprocessor适配。 |
| A* 与失败反馈 | 未知可通行、几何安全连接、途经点、目标失败禁选及同观测换点。 | 未知有风险；几何可达不等于车辆必达；没有 DWA 停滞检测/脱困闭环。 |
| 多车分配 | 三策略均能运行并拒绝失败目标，通信重连可消除重复目标。 | Voronoi 无本区前沿仍可能闲置，没有跨区任务接管或工作量平衡。 |
| 配置与时序 | simulate/evaluate 严格 YAML、可选 collection 块、默认值/快照、明确物理步和已执行目标日志。 | 训练字段尚未实现；并非所有内部常数已配置化。 |
| 评测与复现 | 固定状态/地图/种子、逐步日志、实际指标；三算法 Outdoor 同图 5000 步验证。 | 只有有限地图/种子实证；1000 组 Maze 任务的完整结果尚未在本文审核。 |
| 数据与训练 | 原生全局栅格 exporter/loader、Return、筛选、样本预览已实现；旧 TaskExp 已定位。 | 尚无TaskExp训练数据适配器、预训练器或RL训练入口；现有Maze推理权重迁移已验证。 |

已解决的典型停滞是“策略选到原栅格空闲点，但 A* 安全膨胀后判为 goal_blocked，策略反复选择同一点”；第 19 节记录了反馈换点后的恢复。并未消除所有停滞：第 20 节 Voronoi agent 1 曾连续约 28.8 秒近乎静止后恢复，该段尚未专项定位。后续诊断应同时查看 policy 有效目标、global_planner 状态、DWA 状态/安全候选和实际位移，不能把所有停车归为同一个原因。

## 7. 分阶段路线图与验收

| 阶段 | 当前状态 | 下一项验收 / 证据 |
| --- | --- | --- |
| P0 共识与盘点 | 已完成初版，本文持续维护。 | 已有模块边界、旧代码证据、配置快照和迁移差异。 |
| P1 可视化与最小步进 | 已完成。 | 单 YAML、统一运动/碰撞/感知、N 步 N+1 图；原始验证见第 10 节。 |
| P2 策略与控制 | 已完成并扩展。 | Voronoi/APF/RRT、两种 sensor、可选 A*、DWA、目标失败闭环；第 14–20 节有运行证据。 |
| P3 数据采集 | **原生全局栅格采集已实现。** | 评测/采集共用批量 runner；一来源多地图、压缩读写、筛选/Return、A+1 预览；网络专用适配另做。 |
| P3.5 学习策略推理 | Maze vit_crossatt 已迁移。 | 原权重120个actor张量完整匹配；同输入数值对齐、两图各1000步、固定测试集入口，见第27节。 |
| P4 预训练 | 尚未迁移。 | 小数据短训练、保存/恢复、权重映射与推理输入一致性。 |
| P5 强化学习 | 尚未迁移。 | 后端参数实际生效，单 YAML 训练/恢复/评测，无需改写安装目录配置。 |
| P6 多场景与评测 | **场景适配及固定测试集评测入口已提前实现。** | 已有三算法单图长运行；后续审核完整测试集结果、扩展多地图/多种子统计与学习策略评测。 |

包名、配置库和基础运行环境已确定：`maexp-platform`、`maexp`、PyYAML、Python >=3.8，NumPy/Matplotlib CPU 路径；最近完整测试覆盖 Python 3.8 和 3.13。PyTorch 不是基础运行依赖；旧 1.9 环境已用于 `.pt` 测试集加载。预训练/RL 使用的 PyTorch 版本、设备和后端仍待后续确定，不据此承诺旧 RL 栈可在新 Python 上直接运行。

## 8. P3 原生数据采集与下一步边界

2026-10-18，按用户确认新增单来源多地图采集。不引入多来源采样、独立 collect 模式或第二套环境步进；不保存原始观测点云，不在导出阶段将车辆居中、裁剪或缩放成网络图像。现有 TaskExp 固定局部图不是基础数据格式。

### 8.1 共用 runner 和 YAML

`__main__` 按 collection/evaluation 配置块选择 `run_batch`；无块走 `run_simulation`。`run_evaluation(config)` 保留为兼容包装。batch 共用任务循环、逐组配置、失败记录、进度和汇总；评测按测试集姿态，采集按同一 scene/map_root 下的地图列表及每图 episode 数。种子为基础 seed + episode 索引。多地图采集要求 initial_states:null，防止把一图固定姿态误用到其他图。

```yaml
collection:
  map_names: [map70, map71]     # 省略则使用 environment.map_name
  episodes_per_map: 1
  sample_every_n_steps: 20
  gamma: 0.6
  min_episode_coverage: 0.55
  min_return: -100.0
  preview_samples: 1           # 每个 episode 最后保留的 N 条样本，0 关闭
```

所有 collection 字段严格校验；同来源地图共用现有车辆/感知/规划参数。若需要其他来源，应分别用其 YAML 启动，不隐式切换参数。四份实际采集配置为 [Maze](configs/voronoi_maze_collect.yaml)、[Random3](configs/voronoi_random3_collect.yaml)、[Indoor](configs/voronoi_indoor_collect.yaml)、[Outdoor](configs/voronoi_outdoor_collect.yaml)。验证配置 min_episode_coverage:0 只用于检查早期样本，正常默认仍为 .55。

### 8.2 原生样本 schema 2（各车独立历史）

一个文件对应某个采样时刻的全体车辆，按 agent_id 升序排列；保存三通道原始全局输入，自身优先排列、网络归一化和局部裁剪留给未来适配器。`data.collection.load_sample(path)` 使用 allow_pickle=False 回读样本，并按 map_name 及批次 metadata 中的相对路径附加独立 GT；历史 per-run metadata 布局也可读取。

| 字段 | 语义 |
| --- | --- |
| input: uint8[A,3,X,Y] | 通道0：自身累计空闲区域（0/1）；通道1：自身累计观测障碍边界（0/1）；通道2：当前车辆后轴位置单元（自身2、直接可通信邻居1、其余0）。静态历史不融合其他车。沿用 policy.preprocessor 的 resolution 和栅格对齐；采集 origin/shape 按本图边界四周各外扩至少1米并取整。不以车辆居中、不裁剪或 resize，状态仍用世界坐标。 |
| schema_version: int32 标量 | 当前数据版本2，独立历史与边界真值语义。 |
| map_size_m / map_bounds（metadata） | 每张地图真实物理长宽及 [xmin,xmax,ymin,ymax]，采用 PointCloudMap.bounds，含半格地图单元边距。不是 GT 张量尺寸。 |
| origin / shape / resolution / canvas_padding_m（metadata） | 本图采集画板的世界原点、栅格尺寸、米/格分辨率和每侧1米外扩值；实际边距可因栅格对齐/取整略大。集中记录于批次 metadata.json 的 maps[map_name]。 |
| map_name（样本） | 该联合样本所属地图；用于从批次 maps 元数据关联对应的 GT。 |
| states: float32[A,4] | 当前采样时刻的世界坐标后轴 [x米,y米,speed米/秒,heading弧度]。 |
| communication_mask: bool[A,A] | 当前直接通信关系；稳定车辆身份由数组顺序表示，训练适配器必须遵守通信条件。 |
| goals: float32[A,2] / goal_valid: bool[A] | 当前最终探索目标世界坐标及有效性；经过 A* 失败排除，未把拒绝目标当作监督，不保存途经点。 |
| step: int64 标量 | 当前物理步编号；用于样本身份和去重。 |
| collided: bool[A] / training_mask: bool[A] | 当前是否已碰撞，以及最终监督筛选结果：目标有效、区间起止均无碰撞、Return 严格高于 min_return；其他车辆上下文仍保留。 |
| GT: uint8[X,Y]（回读附加） | 独立全局空闲/边界标签，与 input 同一世界栅格；每图保存一次。只按源 freespace/boundary 标记：0 未标注、1 空闲、2 边界；不填充 obstacles 内部。障碍内部、Outdoor 无源点和工作区 padding 保持未标注，训练应屏蔽 GT==0。 |

新采集的最终 step NPZ 恰好保存10个字段：schema_version、map_name、input、states、communication_mask、collided、goals、goal_valid、step、training_mask。每图 GT.npz 保存 schema_version:int32、GT:uint8[X,Y]、origin:float64[2]、resolution:float64；回读时附加后三者。metadata.dataset.sample_fields 列出最终样本字段。保留 input 三通道以兼容现有 schema2 读取方，TaskExp 会重新构造位置通道。

历史完整 schema2 中的 dynamic、agent_ids、controls、timestamp、decision_revision、waypoints、waypoint_valid、reward、Return、next_state、next_collided、next_step、next_timestamp、terminated、truncated 不再写入最终样本。它们不参与当前预训练输入/loss；奖励与后续碰撞仍在采集筛选阶段使用，.pending 临时数据正常结束后删除。已有文件不改写；预览兼容旧字段，缺少 dynamic/next_step 时省略动态叠图和后续时刻。精简后不能仅从样本重算回报筛选或恢复 transition。

采集 preprocessor 的观测历史只消费平台量测；数据层按当前地图边界计算私有画板，沿用规划分辨率/栅格对齐并强制 sharing:none；不会读取 policy 私有状态、修改其通信配置或改变 RNG。规划端仍按 policy.preprocessor.sharing 选目标，采集端始终分别保存各车自身静态历史；通信只影响通道2的邻居位置标记。静态真值只进入标签文件；采集画板自动覆盖本图及每侧至少1米余量，不再受 policy.shape 限制。规划器仍独立使用 YAML 的工作区；改变采集画板不修改规划参数。

此处 schema_version 是数据格式版本，YAML schema_version 仍为1。load_sample 支持 schema2 和历史 schema1，以及两者的历史 per-run 目录，不把历史融合图伪装成独立历史；历史 GT 也保持原语义。精简目录在批次 metadata.dataset.layout 标记 compact_episodes，仍是相同的 schema2 三通道/边界语义。新 GT 文件/metadata 标记 schema2 和 freespace_and_boundary_only。同一批次地图缓存必须匹配格式，不能混用旧 GT。不同地图的 input/GT 长宽可以不同；后续网络组 batch 时由数据适配器 padding 或 resize，并同步处理标签。

### 8.3 时序、筛选和产物

观测 step 0 开始首区间；每个物理步更新采集历史，到采样间隔时关闭上一段并开始下一段。采集临时数据记录当前最终目标及实际后续区间，reward 累加 step+1 到 next_step 的真实奖励。episode 结束后倒序计算 Return（gamma 按采样区间折扣，最后不足间隔也使用真实奖励，不 bootstrap），再应用覆盖率与逐车目标筛选。覆盖率达到 min_episode_coverage 且至少一车 training_mask 有效才发布上述10字段样本；不合格样本记录计数，不写入正式 samples。无原始点云、无伪造终末状态。

```text
collect_<UTC>_<id>/
├── config.original.yaml / config.resolved.yaml
├── metadata.json                 # dataset：统一编码/语义；maps：各地图尺寸/坐标/哈希/GT 路径
├── episodes.jsonl / summary.json
├── maps/<map_name>/GT.npz         # 每图一份监督矩阵，保留空闲/边界标签
├── episodes/episode_<index>_map<name>/
│   └── step_<t>.npz              # 目录内仅样本，无配置、日志或 metadata 副本
└── previews/episode_<index>_map<name>/
    └── step_<t>.png              # 可选 A 个 input + 1 个 GT，从保存文件回读生成
```

每个 episode 的初始状态、seed、状态和 summary 统一写入批次 episodes.jsonl，summary 记录候选/保存/剔除的联合样本数、有效车辆标签数及无效目标/碰撞/低回报计数（原因可重叠）；batch summary.json 汇总进度与样本数。采集实时累计与评测一致的覆盖率首达步、奖励和行程统计，不写逐步日志；单仿真原始输出保持原样，evaluation 采用第29节精简布局。若另开仿真图片/视频，则集中写到 visualizations/<episode>/，不写进样本目录。staging 使用 .pending，不被 loader 发现为正式样本；成功完成后删除。崩溃/失败目录不得当作完整数据集，自动恢复与训练集切分未实现。移动数据时应携带整个批次，以保留集中式 metadata 和 GT。

### 8.4 下一步

当前是通用数据基座，不直接冒充旧 TaskExp 的 input[A,3,128,128]/label/GT/Return .pt 样本。后续在数据适配器中按网络需要选择全局图或生成局部图、转换已有位置通道的数值编码、自身优先排列、目标坐标与通信 mask，并校验图像和标签的同一变换。TaskExp 的固定 125 坐标尺度、归一化统计与目录 1–10 扫描仍须在专用适配阶段处理。Maze 网络policy与固定测试集评测已经接入；之后补训练数据适配和短预训练，不把训练逻辑放进环境或车辆。

## 9. 讨论与验证记录

| 日期 | 事项 | 结论 / 证据 |
| --- | --- | --- |
| 2026-10-18 | 精简采集产物 | episode 只存 NPZ；GT 留在 maps；元数据集中，Hometown 1000 步的全部50条样本与此前一致，见第26节。 |
| 2026-10-18 | 采集画板按地图定尺寸 | 记录 map_size_m/map_bounds；input 与 GT 共用本图自动外扩画板，规划配置不受影响。 |
| 2026-10-18 | P3 采集语义修正 | 数据 schema2：独立三通道、边界 GT；旧 schema1 只读兼容，规划端参数和融合行为保留。 |
| 2026-10-18 | P3 全局栅格采集 | 单来源多地图、共享 batch runner、压缩全局样本/独立 GT、区间 Return/筛选、A+1 预览；不保存原始点云，网络适配另做。 |
| 2026-10-18 | 当前架构与进度归档 | 按实际源码重写第 0–8 节，补齐三策略、A*、失败目标闭环、多场景、视频与 evaluate 的现状；保留阶段历史，明确 P3 尚未实现及下一步数据契约。此次仅修改本文。 |
| 2026-10-13 | 建设方式 | 用户要求在当前仓库创建新平台子目录，文档放入其中。 |
| 2026-10-13 | 第一阶段与首个示例 | 用户选择仿真 → 规划基线 → 数据采集，以及 Maze + Voronoi。 |
| 2026-10-13 | 模块化诉求 | 用户要求更好地分开仿真环境、智能体、policy 和 local planner。 |
| 2026-10-13 | 仓库盘点 | 静态阅读 MAexp 与 TaskExp 的入口、组件、配置、补丁及数据读写；尚无运行兼容性结论。 |
| 2026-10-13 | 初次建立文档的改动范围 | 对照首次写入前后两仓库既有的 66 个源码、配置和文档文件的 SHA-256，内容均未改变；首次仅新增本文。 |
| 2026-10-13 | 配置与策略归属 | 用户要求一份 YAML 配置并启动实验，网络及规划决策均位于 `policies/`；本文补充配置映射和加载规则草案。 |
| 2026-10-13 | 可视化优先 | 用户要求实现时先提供逐步全局探索图；P1 调整为可视化与最小步进。 |
| 2026-10-13 | 现有环境盘点 | 用户提供 maexp 环境位置；只读核对 MARLlib 1.0.3 的加载逻辑与 11 份 YAML，并新增配置参考快照。 |
| 2026-10-13 | 配置盘点验证 | 快照中的 11 份配置与源文件解析结果一致，源文件 SHA-256 未改变；文档 YAML 示例可解析。两仓库既有的 66 个文件内容未改变，本轮仅更新本文并新增参考快照。 |
| 2026-10-13 | 开始 P1 | 用户要求开始第一阶段并提供原地图路径；实施步骤记录在 [phase1.md](plans/phase1.md)。 |
| 2026-10-13 | P1 验证 | Python 3.13 与原环境 Python 3.8 的 26 项 unittest 均通过；真实 map70 运行 60 个物理步并保存 61 张 PNG，已检查 0/30/60 步图像。 |
| 2026-10-13 | P1 独立审查 | 发现失败 reset 状态污染和整车随机初始化筛选不一致，均由失败回归测试复现并修正；完整测试恢复通过。 |
| 2026-10-13 | P1 范围复核 | 原有 66 个源码/配置/文档文件 SHA-256 未变化，原环境 11 份配置未变化；本次运行的地图及新源码校验值与最终文件一致。 |
| 2026-10-14 | P2 量测边界 | 用户确认世界坐标。平台返回当前点云包；policy 内 preprocessor 负责记忆、通信融合与算法表示。实施记录见 [phase2.md](plans/phase2.md)。 |
| 2026-10-14 | P1 行为保留 | 新固定控制运行 61 条记录的所有原有字段，与 P1 历史运行逐项完全一致。 |
| 2026-10-14 | P2 初步验证 | Python 3.13 / 3.8 各 53 项测试通过；map70 运行 300 步、301 张图，覆盖率 13.74%→55.84%，三个智能体均未碰撞。独立审查进行中。 |
| 2026-10-14 | P2 范围复核 | 原有 74 个源码/配置/文档、原环境 11 份配置、3 份地图校验不变；运行记录的 27 份新源码与文件一致。 |
| 2026-10-14 | P2 最终验证 | 独立审查复现并修复短预测时域和通信重连重复目标，另修复超速状态恢复；56 项测试在 Python 3.13 / 3.8 通过。最终复跑 300 步、301 张图，55.84% 覆盖率，无碰撞；默认日志及已检查图片与修复前一致。 |

## 10. P1 实现与使用

从当前 MAexp 仓库根目录运行：

```bash
platform_next/.venv/bin/python -m maexp --config platform_next/configs/visualize_maze.yaml
```

新安装与参数说明见 [README.md](README.md)。当前工作区的 `.venv` 已安装新包并读取现有依赖，原 maexp 环境未修改。社区独立安装时，可以新建普通 venv 并安装本项目。

P1 的具体职责与接口：

| 文件 | 接口 / 职责 |
| --- | --- |
| `core/config.py` | `load_config`：唯一 YAML、严格字段/类型校验、重复 key 检查和路径解析。 |
| `envs/maps.py` | `PointCloudMap.load`：原点云格式，只读地图及资源验证。 |
| `agents/vehicle.py` | `Vehicle`：后轴运动、中心/轮廓/几何；保留原运动公式。 |
| `agents/sensors.py` | `PointCloudLidar`：原距离与角度遮挡规则，输出可见点掩码。 |
| `envs/exploration.py` | `reset/step/observation/snapshot`：统一物理步、碰撞、感知、通信连通性、奖励与终止。 |
| `policies/scripted.py` | `ScriptedPolicy.act`：固定低层控制输入，用于基础调试。 |
| `visualization/global_map.py` | `GlobalRenderer.render`：只读取快照，无桌面 PNG。 |
| `runners/simulation.py` | `run_simulation`：组件编排、独立运行目录、配置/版本/校验记录和逐步 JSONL。 |

验证运行产物：`runs/maze_visualization/run_20261013T124752Z_80fe4581/`。最终覆盖率为 16.05%；固定控制输入下一个智能体发生碰撞，图中已用 X 标记并冻结其运动。这是直接控制的调试运行，后续 P2 将接入局部避障。

运行目录包含原 YAML、补齐默认值的 YAML、软件版本与源码/地图 SHA-256、逐步状态/动作/奖励 JSONL、运行摘要和逐步 PNG。每次运行使用独立目录；终止帧即使不在保存间隔上也会保存。

明确的迁移边界：

- P1 是 NumPy CPU 路径，已验证原运动矩阵分支的数值等价和感知的关键遮挡行为；尚未验证完整旧 episode、GPU 或训练格式兼容性。
- 仿真 step 输出同一时刻的运动、碰撞、感知与探索统计；初始化覆盖率显示实际初始感知结果。该时序和原脚本中部分滞后状态/清零统计不同，后续对照时应明确记录。
- 原动力学中的轴距与速度保护行为保留并显式配置；整车/后轴碰撞检测由 YAML 选择。
- 当前目标图层接口已具备，P1 固定控制策略没有探索目标；P2 的网络或规划目标策略统一接入 `policies/`，局部控制接入 `local_planners/`。
- Ray 与学习算法的快照是迁移参考，P1 未启动训练或数据集采集。

## 11. P2 实现与使用

从当前 MAexp 仓库根目录启动自主探索：

```bash
platform_next/.venv/bin/python -m maexp --config platform_next/configs/voronoi_maze.yaml
```

| 文件 | 接口 / 职责 |
| --- | --- |
| `core/observations.py` | `PointCloudObservation`：当前世界坐标点云、原点/时间、自身状态和碰撞标记。 |
| `policies/preprocessors/pointcloud_grid.py` | `reset/process`：每个智能体独立历史、当前通信组内融合、算法栅格与坐标转换。 |
| `policies/base.py` | `PolicyDecision`：明确 `goals/controls`、有效标记、决策版本和诊断。 |
| `policies/planning/frontier.py` | 前沿、已知可通行路径 BFS、前沿聚类和效用区域。 |
| `policies/planning/voronoi.py` | `reset/act`：通信组内分区和目标分配，周期/到达/目标障碍重规划。 |
| `policies/factory.py` | 按配置构建决策，不传入环境或地图对象。 |
| `agents/vehicle.py` | `integrate_state`：实际推进和 planner 预测共享原运动公式。 |
| `local_planners/dwa.py` | `reset/plan`：量测障碍缓存、动态窗口、预测轨迹间距、控制及制动诊断。 |
| `runners/simulation.py` | 决策类型分派、组件 reset、目标/控制记录和独立调试快照。 |

当前兼容组合为 `voronoi + dwa` 与 `scripted + none`。YAML 的所选组件独立补齐默认值，未使用的参数不能悄悄混入其他组件；未知字段、错误类型/范围与不兼容组合均明确拒绝。`policy.preprocessor` 的工作区由配置给定，超界观测在初始化决策中报错后不会创建运行目录。

Voronoi 的 `replan_interval` 以物理步计数，到达与目标障碍允许提前更新。DWA 每个物理步根据当前点云和有效目标计算控制。日志的 `policy.observation_step` 标明决策使用的量测时刻；step 1 执行 step 0 观测产生的控制。图和日志中的目标属于刚执行的控制，终止后不生成新目标。无目标记录为 JSON `null`，planner 制动。

P2 当时的 300 步验证记录为 `runs/maze_voronoi/run_20261014T025842Z_e0d63eb4/`，301 张连续 PNG；覆盖率由 13.74% 增至 55.84%，以 `max_steps` 结束，无碰撞。已检查 0/150/300 步的坐标、目标、轨迹与终止图；审查修复后复跑的日志和上述图片哈希一致。该历史目录目前不在工作区，当前可查看的真实地图运行产物与校验见第 12 节。此记录是短运行的接口与行为验证，未声明全地图完成探索或所有地图无碰撞。

与旧算法的明确差异：

- 修正 `ft_global_goal.py` 中两处距离/智能体索引引用错误。等距分区稳定归属首个智能体，避免所有等距候选同时丢失。
- 用已知可通行路径计算可达前沿，随机 fallback 仅在可达前沿中选取；无目标不会生成未知区域内的任意坐标。
- 前沿效用分配连续扣除已分配目标附近的未知区域；已锁定目标保留，减少重复效用分配。
- DWA 复用车辆积分并检查所有预测步的间距，包含硬阈值和软间距代价；不沿用旧实现只检查最终中心点的规则。
- 通信重连后立即解锁并重新分配重复目标，不必等到下一周期。组内按智能体 ID 稳定保留一个原目标。
- 动态窗口按预测时域和速度上限收窄加速度样本，同时保留零加速度和制动；超速初始状态只能选择减速候选。`prediction_steps >= 3`，避免旧积分位置响应延迟造成短时域评分退化。静态历史归 planner，动态量测不写入静态缓存；没有安全候选时使用有界制动。

当前仍为平面 Maze、NumPy CPU 和模拟 free/obstacle 点语义。DWA 的有限时域可能出现局部卡住，动态量测暂按当前形状预测；尚未实现跨场景完整评测、网络 policy、数据标签导出或训练。P3 需要对齐样本字段、自身优先邻居排序、GT/Return、筛选条件与下游数据读取，继续保持这些输入整理和采集职责的边界。

## 12. 两张地图的 1000 步验证与倒车诊断

2026-10-14，用户要求完整运行两张探索地图，每张上限 1000 步，并询问车辆倒着行驶的原因。本轮选择现有 map70 和不同布局的 map71，均使用原地图、3 个智能体、Voronoi + DWA、世界坐标点云和逐步 PNG。两张地图的 free/obstacles/boundary SHA-256 均不同。

独立的完整 YAML 为 `voronoi_maze_map70_1000.yaml` 和 `voronoi_maze_map71_1000.yaml`。`max_steps: 1000`、`termination_coverage: 0.95`、`save_every_n_steps: 1`。map70 保留原固定初始状态，便于衔接 300 步结果；map71 用 `seed: 4` 自动选择合法初始状态，具体状态保存在 reset 日志。允许覆盖率达标或所有智能体失效提前结束；运行至步数上限不等于完成地图探索。

### 12.1 倒车原因与复现

- 车辆使用后轴状态 `[x,y,v,yaw]`。平移更新为 `x += dt*v*cos(yaw)`、`y += dt*v*sin(yaw)`，负速度表示真实倒车。
- renderer 的箭头使用 `yaw`，显示车头方向；它没有表示有符号的实际运动方向。
- DWA 的动态窗口包含正、负加速度，并允许速度在 `[-speed_limit,+speed_limit]` 内；只根据预测终点的目标距离和障碍间距选取候选，没有前进偏好、朝向代价或倒车惩罚。
- map70 的 0 号车初始为 `[48,78,0,0]`，车头向 +x；第一个目标为 `[39,78]`，位于车后。实际第一步控制为 `[-2,0]`，预测 10 步后为约 `[47.1,78,-2,0]`，倒车直接缩短目标距离。因此目前持续倒车是候选空间与评分共同产生的行为。
- 本轮仅改变实验 YAML 的地图、上限与初始状态选择，不修改运动模型或 DWA 行驶偏好。后续建议把前进优先、允许倒车及倒车代价作为 local planner 参数；具体行驶模式待对齐。

### 12.2 运行记录

两张地图均完整执行到 1000 步上限，均无碰撞；各有 1001 条连续日志和 1001 张连续 PNG（含初始化）。两张均未达到 95% 的完成阈值，不能称为完成地图探索。

| 地图 | 初始覆盖率 | 最终覆盖率 | 剩余可通行点 | 最后新增探索的 step | 终止原因 |
| --- | --- | --- | --- | --- | --- |
| map70 | 13.74% | 93.53% | 393 / 6076 | 994 | `max_steps` |
| map71 | 11.44% | 94.12% | 357 / 6076 | 988 | `max_steps` |

结果与图片：

- map70：[summary.json](runs/maze_map70_1000/run_20261014T031157Z_60855baf/summary.json)、[analysis.json](runs/maze_map70_1000/run_20261014T031157Z_60855baf/analysis.json)、[1000 步全局图](runs/maze_map70_1000/run_20261014T031157Z_60855baf/frames/worker_000/env_000/episode_000000/step_001000.png)。
- map71：[summary.json](runs/maze_map71_1000/run_20261014T031157Z_d913cbb5/summary.json)、[analysis.json](runs/maze_map71_1000/run_20261014T031157Z_d913cbb5/analysis.json)、[1000 步全局图](runs/maze_map71_1000/run_20261014T031157Z_d913cbb5/frames/worker_000/env_000/episode_000000/step_001000.png)。
- [覆盖率曲线](runs/maze_1000_report/coverage.png) 与 [汇总及校验](runs/maze_1000_report/report.json)。已人工检查两张终止图的布局、轨迹、目标、朝向、覆盖率和结束标记。

### 12.3 倒车统计与校验

通过相邻后轴位置的位移与前一步车头方向的内积，计算**实际移动时**的倒车比例；剔除静止步，避免将碰撞后冻结或已制动的车辆误计为持续倒车。

| 地图 | Agent 0 | Agent 1 | Agent 2 |
| --- | --- | --- | --- |
| map70 | 999 / 999（100%） | 999 / 999（100%） | 824 / 824（100%） |
| map71 | 999 / 999（100%） | 0 / 999（0%） | 0 / 712（0%） |

这说明当前控制确实允许长期倒车；图中车头朝向与实际运动方向不同。map71 两辆车持续前进，与同一运动模型和 renderer 的定义一致。DWA 每次只评价短期预测结果，在已经建立的速度方向上继续行驶通常比先制动再换向更有利，因此初始选择会长期延续；候选同分时 `argmin` 取首个候选，采样排序也未提供前进优先规则。

本轮未改动任何仿真、policy、planner 或 renderer 源码。执行前后核对的 27 份包源码与 6 份地图文件 SHA-256 不变；两次运行的源码/地图校验、原 YAML、完整步号、完整图片号和决策消费的观测步均通过验证。新改动限于两份完整实验 YAML、运行结果/诊断图表和文档。

建议下一步将 local planner 的行驶方向策略配置化：前进优先，必要时允许倒车，并显式配置倒车代价。若需要严格禁止倒车，应约束候选速度并核对目标在车后时的转向和绕行；平台的物理能力与 policy 的点云输入边界继续保持独立。

## 13. robot2 后期停止的诊断

2026-10-14，用户询问 robot2 为何在探索后期停止。本轮只读分析两次 1000 步日志，并用记录的控制回放环境量测、重建 policy 自有栅格。回放状态逐步与原日志完全一致，未修改平台、policy 或 planner 代码。

| 地图 | 最后一段无目标开始 step | 速度降至 0 的 step | 开始保持静止的 step | 当时 robot2 可达前沿 | 分给 robot2 的前沿 |
| --- | --- | --- | --- | --- | --- |
| map70 | 815 | 827 | 828 | 21 | 0 |
| map71 | 701 | 713 | 714 | 57 | 0 |

原因链条：

1. 当前 Voronoi 对每个前沿，按已知可通行路径的最短距离选择最近的智能体；等距时优先较小编号。robot2 走完末端支路后，剩余前沿距离 robot0/robot1 更近或等距归它们。
2. 重规划时，robot2 自己分区内没有前沿。`_allocate` 只从 `(owners == index)` 的前沿选择；`random_goal: true` 的 fallback 同样只使用本分区。当前没有跨分区接管或工作量平衡。
3. policy 将 robot2 的目标有效标记设为 false，日志目标为 `null`。DWA 返回 `no_goal` 并制动；速度降到 0 后持续保持静止。

两次 robot2 均未碰撞，停止状态为 `no_goal`，并非 `emergency_brake` 或 `collided`。该状态下 `safe_candidates: 0` 是初始化诊断值：由于没有目标，DWA 未执行候选轨迹评估，不能据此判断没有安全路径。

回放中的具体证据：

- map70 第 814 步观测：剩余 21 个前沿全部可由 robot2 到达，归 robot0/robot1 的数量分别为 5/16，robot2 为 0。最近前沿 `[40,70]` 的路径距离分别为 29/26/49 个 cell，归 robot1；第 815 步开始制动。
- map71 第 700 步观测：剩余 57 个前沿全部可由 robot2 到达，归 robot0/robot1 的数量分别为 25/32，robot2 为 0。最近前沿 `[21,39]` 的路径距离分别为 115/67/67 个 cell，等距归 robot1；第 701 步开始制动。
- map70 第 701 步也曾短暂无目标；第 715 步分区重新获得候选后恢复行驶。因此停下后仍在重规划，当前没有候选时才保持停止。

详细诊断：[map70](runs/maze_map70_1000/run_20261014T031157Z_60855baf/robot2_stop_diagnosis.json)、[map71](runs/maze_map71_1000/run_20261014T031157Z_d913cbb5/robot2_stop_diagnosis.json)。这里的前沿来自 policy 的点云历史栅格，未使用完整地图真值作为决策输入。

后续改进应放在 policy 的联合任务分配中：无本区候选时，尝试接管尚未分配的全局可达前沿，保留已有目标的去重与任务成本约束；确实无可分配任务时显式标记闲置。当前实现不能保证每个机器人持续工作，剩余前沿全部可达也不等于每个机器人都能获得独立任务。

## 14. 可选二维射线雷达与点云对照

2026-10-17，用户确认新增二维雷达，同时保留原感知模型供 YAML 选择，并要求完成后运行探索、直观展示点云变化。本轮在现有 sensor 边界内增加模型选择，不改变 policy 点云字段、车辆运动、碰撞规则、奖励公式或 Voronoi / DWA 参数。

### 14.1 配置、接口与量测语义

```yaml
agents:
  lidar_range: 10.0
  sensor:
    name: raycast_2d
    num_beams: 360
```

省略 `agents.sensor` 或配置 `{name: legacy}` 时，使用原距离 / 角度遮挡规则。`raycast_2d` 默认 360 束，按世界 +x 起始角均匀覆盖一周；量程复用 `lidar_range`，`num_beams` 必须为正整数且不能混入 legacy 配置。`occlusion_cosine` 继续保留给 legacy，对 raycast 无效。

两种模型均在创建时绑定静态地图，每次 `observe(position, dynamic_bodies)` 返回当前量测；`DynamicBody` 提供车身采样点及矩形轮廓，旧模型继续使用原采样点，新模型对轮廓求实际交点。传感器不维护探索历史。位置为传感器世界坐标，即车辆几何中心；360° 扫描暂不需要车头朝向。

`RaycastLidar` 使用 `map_resolution` 和地图范围构建静态占据单元，`obstacles` 与 `boundary` 均参与遮挡。射线逐格遍历，首次静态命中或更近的动态车身命中后停止；恰好掠过占据单元角点时也判为阻挡。静态表示只在初始化构建，各车 / 各步复用。

输出继续使用 `(N,3)`、世界坐标、`z=0` 的平台观测：

- `free_points`：射线扫过且样本距离未越过该束有效量程的原可通行采样点。
- `obstacle_points`：首次命中静态单元内的原边界采样点。
- `dynamic_points`：没有被更近障碍遮挡的车辆轮廓实际交点。

静态点仍有占据单元离散误差，并非逐束连续几何交点；如果首次命中的占据单元没有边界采样点，该束停止但不产生原边界点。当前不模拟量测噪声或扫描时延。平台真值仅用于内部传感器计算、计分及调试，不进入 policy。

### 14.2 两张地图的真实探索

完整配置为 [map70](configs/voronoi_maze_map70_raycast_1000.yaml) 和 `voronoi_maze_map71_raycast_1000.yaml`。与第 12 节各自基线保持相同地图、种子、初始状态、运动、通信、奖励、policy、planner 和逐步可视化设置，仅切换感知模型及实验名称 / 输出目录。

| 地图 | 原模型最终覆盖率 | 新模型最终覆盖率 | 执行时步数 / 图片数 | 碰撞 | 结束原因 |
| --- | --- | --- | --- | --- | --- |
| map70 | 93.53% | 93.66% | 1000 / 1001 | 三车均无 | `max_steps` |
| map71 | 94.12% | 80.02% | 1000 / 1001 | 三车均无 | `max_steps` |

两次新运行均未达到 95% 阈值。覆盖率变化同时包含量测可见性变化和后续决策 / 轨迹变化；一次运行不足以声明新模型提高了探索性能。

- map70：[summary.json](runs/maze_map70_raycast_1000/run_20261017T092934Z_b5272a2a/summary.json)、[终止图](runs/maze_map70_raycast_1000/run_20261017T092934Z_b5272a2a/frames/worker_000/env_000/episode_000000/step_001000.png)。
- map71：[summary.json](runs/maze_map71_raycast_1000/run_20261017T092934Z_8002c334/summary.json)、[终止图](runs/maze_map71_raycast_1000/run_20261017T092934Z_8002c334/frames/worker_000/env_000/episode_000000/step_001000.png)。

运行时各保存了 1001 张逐步图片；后续按用户要求清理可视化产物，最终两次运行各保留 step 0 和 step 1000，完整 `steps.jsonl`、配置、metadata 和 summary 保留。审查修复前的两次重复运行目录已删除。

### 14.3 直观点云对照

本轮曾生成交互 HTML、静态点云图和 62 个同位置样本，供用户查看。每个样本对两种模型使用完全相同的位置、地图和动态几何，差异不混入轨迹变化；灰色真值仅作调试背景。用户查看后要求清理，这些临时网页、对照图、采样数据及生成脚本已删除，保留结论如下：

- 墙后障碍及车辆：原模型返回 18 个静态点、25 个车辆点，新模型只返回前墙 9 个静态点、0 个车辆点。
- 单个占据单元的阴影：原模型返回 80 个 free 点，新模型返回 86 个，新增 6 个点位于旧角度规则过宽的遮挡区。
- map70 同位置点云：新轨迹 step 1000、agent2；原 free / static 为 176 / 22，新模型为 182 / 16。
- map71 同位置点云：新轨迹 step 250、agent2；原 free / static 为 272 / 19，新模型为 279 / 15。

原 62 个样本包含两张地图两种轨迹上的 60 个同位置对照和 2 个可控示例。查看服务已停止。

### 14.4 验证与兼容性

添加传感器时，完整 69 项 unittest 在 Python 3.13 与原环境 Python 3.8 均通过。新增 13 项覆盖首次静态命中、墙后车辆、车辆挡墙、实际动态交点、360° / 量程、墙角、占据内部、无历史累积、波束数量、严格配置和单 YAML 逐步运行；可视化开关保持事件记录一致。这份新增的临时传感器测试文件后续按用户要求删除，原有 56 项测试保留。

独立审查复现一处平行墙边漏视：射线恰好沿栅格边界平行行进时，原遍历只检查一侧单元。新增 x/y 对称回归测试 RED→GREEN，补查相邻占据行 / 列，确保闭合墙边也阻挡射线和后方车辆。审查者复核后 13 项传感器测试通过，无剩余重要问题；本节图片和统计均在修复后重新运行生成。

添加完成后，默认模型重新计算两张旧配置的完整 1000 步，与第 12 节历史日志各 1001 条 event 字典逐项完全相等，涵盖状态、控制、目标、决策版本、奖励、覆盖率、碰撞和 planner 诊断。该次临时兼容性报告及复现脚本已随对照目录清理。

运行验收时，源码 / 地图 SHA-256 与最终文件一致；两张地图各 1001 条日志及当时的 1001 张 PNG 编号连续，决策消费的观测步正确，初始状态与对应旧运行相同。已检查真实地图中间图、点云静态对照和可控遮挡图。清理未改变传感器实现和运行配置。

## 15. Random3 / Indoor / Outdoor 适配与视频

2026-10-17，按用户确认的方案实施。统一使用三车、种子 4、Voronoi + DWA，每张最多 1000 个物理步，覆盖率超过 95% 可提前结束。读取现有 `map/random3` 的 map71/map72、Indoor 的 Hometown/Beach、Outdoor 的 Austin_0_map/Boston_2_map；未生成新的 Random 地图。

### 15.1 数据与感知语义

- 原地图文件只读。旧 Indoor 生成器 `map/indoor/data_process.py` 给 free/obstacles/boundary 都预置一行 `[0,0,0]`，加载时识别三个数组首行均为原点的旧数据格式，移除各自这一行并稳定去重。真实原点仍可能作为障碍保留。Outdoor 只去重，不把首行直接当作占位。删除计数保存到 metadata。
- 原感知 `legacy` 和 `raycast_2d` 默认的 `map_points` 语义保留。六份新配置显式选择 `agents.sensor.free_space: ray_cells`，向既有世界坐标 `(N,3)` 观测提供射线经过的空闲单元中心和首次命中静态单元中心。静态单元由 obstacles 与 boundary 共同构建，动态车辆依然使用矩形轮廓交点。
- 只有实际扫过且位于首个遮挡前的单元才能成为 free；未扫描和墙后区域为未知。这是在现有点云构造的占据模型内进行的判断，未采样障碍的真实性仍受源数据限制。“没有 free 点”本身不直接转换为空闲。命中判定按射线交点距离，返回的单元中心允许比量程远至多半个单元对角线。
- Sensor 无历史；policy/preprocessor 继续自行累积、通信融合。环境保留额外的单元量测历史只用于调试快照。覆盖率、奖励及终止仍统计归一化后原 free 采样点的可见比例，不改为单元数或物理面积比例。
- Indoor 配置分辨率为 0.1 m，车长/宽/轴距与速度、加速度、半径按原示例的 0.1 倍设置。Random3 为 1 m；Outdoor 为 1.5 m，工作区参数显式写在 YAML 内，不从真值注入 policy。

### 15.2 检查与修复

1. Outdoor 的 free 点不规则且经过稀疏采样；仅将这些样本落格会破坏四邻接连通。在相同初始位置、相同动态车辆、同样 360 束/20 m 量程下，Austin 的当前 free 点从 271 增至 474，可从自身位置到达的空闲格从 10 增至 474；Boston 的 free 点从 206 增至 364，可达格从 10 增至 364。见 [同位置感知对照图](runs/multiscene_evaluation/outdoor_sensor_comparison.png) 和 [统计](runs/multiscene_evaluation/outdoor_sensor_comparison.json)。这验证了局部观测连通性的改善，不代表完整探索性能提升。
2. 初轮 100 步试跑复现 Outdoor 的离散误差问题：Austin 第 60 步，原障碍点距离 1.085 m、其单元中心距离 1.315 m；Boston 第 55 步分别为 1.087 m 与 1.475 m。原配置碰撞阈值 1.1 m、安全余量 0.1 m，DWA 会认为候选安全但环境判碰撞。Outdoor 新配置使用余量 1.2 m（大于 `1.5/sqrt(2)` 最大栅格中心偏差）和 clearance 2.5 m，六图重新试跑各 100 步均无碰撞。未改车辆物理或环境碰撞规则。
3. 独立审查发现射线在量程内进入障碍单元、但该单元中心在量程外时，会停止扫描却漏报静态障碍。新增回归用例复现后修复，仅改变 `ray_cells` 的命中单元返回；默认 `map_points` 原样本距离规则保留。
4. 视频模块按 PNG 的数字步号编码，支持不连续保存、奇数尺寸补齐、失败时保留图片和旧 MP4、成功后原子发布。真实编码、解码帧数/颜色顺序、损坏图片及交互打开选择均有验证。FFmpeg/libx264 启动预检在创建运行目录前执行。

### 15.3 使用方式

六份配置位于 `configs/voronoi_{random3,indoor,outdoor}_*_1000.yaml`。例如：

```bash
cd platform_next
.venv/bin/python -m maexp --config configs/voronoi_outdoor_Austin_0_map_1000.yaml
```

视频使用 `visualization.video: {enabled: true, fps: 10.0, ffmpeg: ffmpeg, open_on_finish: ask}`。本工作区 FFmpeg 位于 `/root/miniconda3/bin/ffmpeg`；若不在 PATH，先设置 `PATH=/root/miniconda3/bin:$PATH`，或修改配置的 `ffmpeg` 路径。`fps` 是已保存图片的播放帧率；每张保存图片出现一次，不根据物理步间隔补帧。交互终端结束后询问是否打开，只有肯定答复才启动默认播放器；批处理不会打开或等待输入。默认配置仍关闭视频。

### 15.4 六张地图评测结果

所有正式运行均在上述修复后执行，保存每个物理步及 reset 图片。每张一个种子、场景尺度与参数各自配置，不用于严格横向排名。

| 地图 | 最终覆盖率 | 物理步 / PNG 数 | 碰撞 | 结束原因 | 视频 |
| --- | --- | --- | --- | --- | --- |
| random3_map71 | 85.22% | 1000 / 1001 | 三车均无 | `max_steps` | [MP4](runs/multiscene_evaluation/random3_map71/run_20261017T111730Z_80f0922f/exploration.mp4) |
| random3_map72 | 71.44% | 1000 / 1001 | 三车均无 | `max_steps` | [MP4](runs/multiscene_evaluation/random3_map72/run_20261017T111738Z_b3ad41ec/exploration.mp4) |
| indoor_Beach | 95.09% | 120 / 121 | 三车均无 | `coverage` | [MP4](runs/multiscene_evaluation/indoor_Beach/run_20261017T111452Z_2194cf2f/exploration.mp4) |
| indoor_Hometown | 79.29% | 1000 / 1001 | 三车均无 | `max_steps` | [MP4](runs/multiscene_evaluation/indoor_Hometown/run_20261017T111452Z_b0ab4d73/exploration.mp4) |
| outdoor_Austin_0_map | 18.61% | 1000 / 1001 | 三车均无 | `max_steps` | [MP4](runs/multiscene_evaluation/outdoor_Austin_0_map/run_20261017T111452Z_cbc66f68/exploration.mp4) |
| outdoor_Boston_2_map | 22.14% | 1000 / 1001 | 三车均无 | `max_steps` | [MP4](runs/multiscene_evaluation/outdoor_Boston_2_map/run_20261017T111511Z_89f32185/exploration.mp4) |

[终止图总览](runs/multiscene_evaluation/final_maps.png) · [覆盖率曲线](runs/multiscene_evaluation/coverage.png) · [完整结果](runs/multiscene_evaluation/report.json) · [最后 200 步规划诊断](runs/multiscene_evaluation/planning_diagnostics.json)。

只有 Beach 达到 95% 覆盖阈值，其余均达到步数上限。Hometown 最后 200 步覆盖率不再增长，两个机器人无目标，另一个有目标但速度为零；Outdoor 的 Austin/Boston 最后 200 步仍分别增加约 1.48/2.69 个百分点，但各有两车停滞。局部观测连通已改善，当前 Voronoi 的分区分配和短时域 DWA 仍不能保证绕障进展或持续分工；本轮未扩展为全局路径规划器，也未通过修改终止条件隐藏停滞。

六次运行共保存 5126 张 PNG 和六个 H.264 MP4，默认 10 fps；Beach 视频 12.1 秒，其余各 100.1 秒。视频未自动打开。

### 15.5 最终验证

- Python 3.13 与旧环境 Python 3.8 的完整 75 项 unittest 均通过，无跳过；包含真实 FFmpeg/ffprobe 验证。新增测试并入现有测试模块，未恢复已清理的临时雷达测试文件或网页服务。
- 默认 legacy 的 Maze map70 与原 map_points 射线模式的 Maze map71 各复跑完整 1000 步，分别与历史 1001 条 event 字典逐项一致，涵盖控制、状态、目标、奖励、覆盖率、碰撞和 planner 诊断。见 [兼容性记录](runs/multiscene_evaluation/compatibility.json)。
- 六次运行的源码与地图 SHA-256、原始配置、连续日志/图片步号、终止帧、决策所消费的观测步均核对通过；逐个 MP4 实际解码计数与 PNG 数一致，均为 800×700、H.264/yuv420p、10 fps。未遗留编码临时目录。
- 预先记录的 25 份原地图及旧实现文件 SHA-256 全部不变；本轮仅修改新平台实现/配置/文档并保存评测产物。完整检查结果见 [verification.json](runs/multiscene_evaluation/verification.json)。

## 16. 可选 A* 全局规划与 Outdoor 对照

2026-10-17，用户要求为 Outdoor 中有目标却因局部规划而徘徊/停滞的情况增加 A*，代码位于 `src/maexp/global_planners/`，允许在 YAML 中开启/关闭。用户明确选择未知区域与已知空闲区域同等可通行。

### 16.1 接口与部分地图处理

- 调用顺序：`当前点云 → Voronoi 探索目标 → 可选 A* 路径 / 途经点 → DWA 控制 → 环境`。原配置省略 `global_planner`，默认 `{name: none}`，保持直接 DWA 过程。
- `AStarPlanner.plan(observation, decision)` 只接收现有量测包和探索目标。它独立维护观测历史，复用 `PointCloudGridPreprocessor` 的栅格转换和连通组融合规则；不读取 `PointCloudMap`、环境快照、真实覆盖率或 policy 私有累积地图。工作区仍来自显式 YAML。
- `allow_unknown: true` 是本轮确认的默认，未知与已知 free 均为代价相同的可通行候选；`false` 则仅走已知 free。未知路径是当前认知下的假设，不能宣称原世界一定可通行。新观测会更新地图并检查剩余路径、对角边以及连续起终点连接；规划路径本身不增加 known free。
- A* 使用八邻接和 octile 启发，不允许从两个占据单元之间对角切角。连续起终点连接成本计入搜索；已有路径可缓存、截去已过部分，目标变化、路径失效、偏离或达到物理步重规划间隔时重新计算。
- 默认障碍间距为 `collision_threshold + DWA safety_margin`，车身碰撞模式额外加后轴至最远车身点半径。图搜索膨胀还包含已观测点到栅格中心的最大误差；连续连接和直线可见的途经点使用真实量测点检查线段间距。未读取隐藏障碍。
- Voronoi 目标可能靠近膨胀带。精确目标不安全时，仅可选择在原 `reached_radius` 内的安全终点，额外扣除 DWA 途经点到达半径和浮点余量，使到达安全终点满足原 policy 的目标到达判据。原探索目标仍记录在 `policy.goals`，实际终点另记 `routed_goal`。
- DWA 继续处理动态车辆、采样控制和车辆动力学。开启 A* 时途经点到达半径为 `min(原 goal_tolerance, resolution/4)`，避免原 1 米阈值让车辆在短途经点之前停住；关闭 A* 时原阈值保持不变。A* 是二维几何路线，不是车辆运动学轨迹，不保证消除所有 DWA 停滞。

### 16.2 配置、图像与诊断

```yaml
global_planner:
  name: astar  # 省略整个字段或 name: none 时关闭
  params:
    allow_unknown: true
    replan_interval: 20
    lookahead_distance: 5.0
    obstacle_inflation_radius: null
```

`lookahead_distance` 单位为米，必须超过 DWA 原到达半径，且不少于工作区栅格分辨率的 `1/sqrt(2)`；半径为 null 时自动推导，显式设置不得小于所需物理间距。配置仅允许当前兼容组合 `voronoi + astar + dwa`。

完整配置：`voronoi_outdoor_Austin_0_map_astar_1000.yaml`、[Boston](runs/goal_feedback_evaluation/voronoi_Boston_2_map/run_20261017T133424Z_6a176385/config.original.yaml)。除开启 A* 和实验名/输出位置外，与第 15 节两张 Outdoor 配置完全相同。种子 4、三车、1000 步上限、射线感知、Voronoi、DWA 参数、物理与渲染/视频参数保持一致。

图中探索目标仍为星标，A* 路径为点线，当前 DWA 途经点为菱形。日志新增 `global_planner`，含消费的观测步、逐车路径、途经点、安全终点、未知路径单元数、膨胀间距及重规划状态。不可达记录 `start_blocked/goal_blocked/no_path`，DWA 接收无有效途经点并制动，不直接追逐原目标。

### 16.3 验证中修复的问题

1. 原 DWA 到达半径 1 米会让短途经点位于“已经到达”的范围，转角处反复零控制。新增每次调用可传的途经点到达半径，默认调用保留原配置；回归测试验证短目标由制动变为前进。
2. 缓存路径只检查节点会漏掉新增障碍阻断的对角支撑单元。现逐次检查节点、对角支撑和连续连接，新增角点遮挡立即触发重规划。
3. 精确目标为原 policy 栅格锚点，不一定是单元中心；仅依赖膨胀栅格会把安全目标误判为阻塞。连续连接改用原始已观测障碍点检查，并对图搜索计入点到中心的量化误差，避免把中心间距当成实际障碍间距。
4. 过小的 lookahead 可能在空地图上也够不到最近的栅格中心。增加分辨率约束，回归验证 resolution=10、lookahead=5 在启动时明确报错。

### 16.4 Outdoor 同条件对照

正式运行使用最终代码。关闭 A* 的两张地图各复跑 1000 步，分别与第 15 节历史的 1001 条 event 字典逐项一致；因此沿用其 PNG/MP4 作关闭对照。除全局规划器选择和实验输出位置外，所有 YAML 参数相同。以下覆盖率仍按原 free 采样点计算。

| 地图 | A* 关闭 | A* 开启 | 提升 | 有目标但低速占比：关闭 → 开启 | 碰撞 |
| --- | --- | --- | --- | --- | --- |
| Austin_0_map | 18.61% | 30.73% | +12.12 个百分点 | 45.90% → 12.53% | 两组均无 |
| Boston_2_map | 22.14% | 28.00% | +5.85 个百分点 | 44.33% → 25.60% | 两组均无 |

低速定义：存在有效、距离超过 `reached_radius=1.5 m` 的探索目标，且速度绝对值小于 0.05 m/s；分母为满足前两项的 agent-step。包含制动与重规划，不能把每个低速帧都视为算法错误。两次开启运行均执行 1000 步、各保存 1001 张 PNG 和 100.1 秒 MP4。

[终止状态对照图](runs/astar_evaluation/final_comparison.png) · [覆盖率曲线](runs/astar_evaluation/coverage_comparison.png) · [完整结果](runs/astar_evaluation/report.json) · [运动与规划统计](runs/astar_evaluation/metrics.json)。

- Austin_0_map：[A* 视频](runs/astar_evaluation/outdoor_Austin_0_map_astar/run_20261017T114726Z_26b5e419/exploration.mp4)，对应配置 `voronoi_outdoor_Austin_0_map_astar_1000.yaml`。
- Boston_2_map：[A* 视频](runs/astar_evaluation/outdoor_Boston_2_map_astar/run_20261017T114726Z_cb892367/exploration.mp4)，对应配置 [voronoi_outdoor_Boston_2_map_astar_1000.yaml](runs/goal_feedback_evaluation/voronoi_Boston_2_map/run_20261017T133424Z_6a176385/config.original.yaml)。

A* 缓解了这两个 episode 的局部停滞，未消除所有停滞，也未达到 95% 阈值。Austin 的 robot2 后期仍因无安全终点停止；Boston 的 robot0 也有长段 `goal_blocked`。当前 Voronoi 不接收不可达反馈、不排除反复失败的前沿，目标还会按 20 步周期重新选择。这些 episode 的“进入当前最终目标到达半径”次数两组均为 0，不能把覆盖率提升解释为已保证每个探索目标都能到达。下一步如需处理剩余问题，应考虑不可达目标反馈/重分配与目标保持策略，而不是放松障碍间距。

### 16.5 固定目标绕障验证与最终检查

为单独验证“绕障到达目标”，另在 31×31 的受控场景保持同一个目标 `[25,10]`，起点 `[5,10]`，中间墙为 `x=15, y=8..22`。仍只向规划器输入 12 米射线雷达的当前点云，未知允许通过；未提供整张地图给 A*。两组使用相同车辆和 DWA 配置：

- 关闭 A*：400 步未到达，距目标 11.53 m，无碰撞。
- 开启 A*：92 步进入 1.5 m 到达半径，最终距离 1.45 m，无碰撞；期间重规划 5 次。

见 [固定目标轨迹图](runs/astar_evaluation/fixed_goal_detour.png) 和 [输入参数/轨迹/统计](runs/astar_evaluation/fixed_goal_probe.json)。此受控验证展示固定目标绕障能力，与 Outdoor 探索中的动态目标更换问题分开解释。

Python 3.13 与 Python 3.8 的完整 92 项测试均通过；独立审查确认原两处路径/到达半径问题已修复，并对 150 个随机场景中的 128 条有效路径逐段核对实际障碍点间距。正式两次运行的源码/地图校验、连续步号、PNG 数、MP4 实际解码帧数（各 1001）、关闭模式行为一致性，以及 25 份原资源/旧源码未改动均核对通过。见 [verification.json](runs/astar_evaluation/verification.json)。视频未自动打开。

## 17. Outdoor 与 Maze 同速的 10000 步可视化测试

2026-10-17，用户要求 Outdoor 速度与 Maze 一致，并指定 Austin_0_map、Boston_2_map 两张地图均开启 A* 运行 10000 步。

核对 `configs/voronoi_maze.yaml` 与现有 Outdoor 配置，三项速度参数本来一致：车辆模型 `agents.max_speed=8 m/s`、`agents.max_acceleration=2 m/s²`、DWA 实际 `speed_limit=2.5 m/s`。本次沿用这些值，无需修改车辆或规划器实现。

新配置：`voronoi_outdoor_Austin_0_map_astar_10000.yaml`、`voronoi_outdoor_Boston_2_map_astar_10000.yaml`。与第 16 节配置相比，只调整实验名/输出目录、`max_steps: 10000` 及 `termination_coverage: 1.0`；后者用于取消 95% 覆盖率提前终止，以观察完整长程行为。所有车辆失效的原终止规则仍保留。原 1000 步配置及产物不变。

两次运行保持种子 4、三车、360 束/20 m 射线雷达、未知同代价可通行、Voronoi + A* + DWA、`dt=0.1 s`。每个物理步及 reset 保存 800×700 PNG，结束后合成 H.264 MP4，10 fps；完整 10000 步对应 1000 秒仿真、10001 张图片和 1000.1 秒视频。交互运行仍允许结束后选择是否打开，本次批处理不自动打开。

### 17.1 运行结果

| 地图 | 1000 步时覆盖率 | 10000 步覆盖率 | PNG 数 | 碰撞 | 视频 |
| --- | --- | --- | --- | --- | --- |
| Austin_0_map | 30.73% | 68.14% | 10001 | 三车均无 | [MP4](runs/outdoor_astar_10000/Austin_0_map/run_20261017T120401Z_5204d6ef/exploration.mp4) |
| Boston_2_map | 28.00% | 90.37% | 10001 | 三车均无 | [MP4](runs/outdoor_astar_10000/Boston_2_map/run_20261017T120401Z_daf9beae/exploration.mp4) |

两次均执行完整 10000 步，以 `max_steps` 结束；每份视频 10001 帧、10 fps，时长 1000.1 秒（约 16 分 40 秒）。每次运行的逐步 PNG、完整日志、原始/解析配置和 metadata 均保留。

[最终状态图](runs/outdoor_astar_10000/final_maps.png) · [覆盖率曲线](runs/outdoor_astar_10000/coverage.png) · [运行摘要](runs/outdoor_astar_10000/report.json) · [逐车运动/规划统计](runs/outdoor_astar_10000/metrics.json)。

延长运行提高了覆盖率，但尚未达到 95%。Boston 结束时三车均为 `goal_blocked`，Austin 两车 `goal_blocked`、另一车仍在移动但覆盖率已出现长段停滞。这些情况保留为当前规划链的已知限制，本轮未修改目标分配、障碍间距或车辆模型。

### 17.2 核验结果

- 两图各 10001 条事件与 10001 张 PNG 步号连续，初始化和 step 10000 均保存；决策消费的观测步正确。两份 MP4 实际解码帧数均为 10001，800×700、H.264/yuv420p、10 fps，编码临时目录已清理。
- 所有逐车速度绝对值均不超过 2.5 m/s（允许 1e-6 浮点误差）；各车实测峰值约 2.5 m/s。
- 前 1000 步与上一轮对应运行的状态、控制、目标、奖励和规划诊断一致，仅 step 1000 的提前结束标记改为继续运行。见 [prefix_verification.json](runs/outdoor_astar_10000/prefix_verification.json)。
- 实现源码与已通过 Python 3.8/3.13 共 92 项测试的版本完全一致；本轮仅新增配置、运行产物和文档，未重复执行未改动的测试套件。两次 metadata 的源码/地图校验与最终文件一致，预先记录的 25 份原资源/旧源码保持不变。见 [verification.json](runs/outdoor_astar_10000/verification.json)。
- Austin 各车最后移动步为 4571/1532/10000；Boston 为 254/2993/7092。Austin 在第 5000 步已达到 68.03%，后半程仅增加约 0.12 个百分点；Boston 第 5000 步为 81.43%，最终为 90.37%。更长运行无法单独解决目标受阻与重复绕行。

## 18. APF 与 RRT 探索策略接入

2026-10-17，按用户确认加入 APF 和 RRT，保留原框架与 Voronoi。两个算法位于 `src/maexp/policies/planning/apf.py`、`rrt.py`，统一输出 `PolicyDecision(kind='goals')`；配置使用 `policy.name: apf` / `rrt`，继续搭配 DWA，可选 `global_planner.name: none` / `astar`。RRT 在这里负责探索目标选择，A* 仍负责目标到途经点的导航。

### 18.1 复用与迁移边界

- 新增 `frontier_policy.py`，通过继承复用现有 Voronoi 的点云预处理、通信组、目标保持和定期重规划生命周期，完整替换其目标分配方法；APF/RRT 不执行 Voronoi 分区。共同使用 `frontier.py` 的前沿提取、BFS、聚类和效用区域工具；RRT 边检查复用 A* 已有的 `segment_is_free`。
- APF 保留旧 `planning_method/ft_global_goal.py` 的前沿簇大小加权逆 BFS 距离吸引势、邻近车辆排斥势和访问惩罚，在已知空闲区域中模拟四邻域势场下降；搜索上限、簇数上限和权重可配置。访问惩罚在每次模拟搜索中重置。
- RRT 保留旧普通 RRT 的随机采样、最近节点、限长扩展及前沿信息增益选点思路，提供前沿采样偏置、扩展距离、迭代与候选数上限。到达未知区域时只保留树已连接的已知空闲前沿；不将未知端点作为目标，候选导航成本改用已知区域 BFS 距离。
- 两者只消费公开观测，不修改观测地图，不引入旧环境、PyTorch、全局随机数或新依赖；避免旧实现的伪造空闲、任意未知随机目标、负索引及 uint8 距离溢出。新目标使用栅格中心；原 Voronoi 的坐标约定不变。未知可通行仍由 A* 的 `allow_unknown: true` 独立控制。
- 搜索失败且 `random_goal: true` 时，仅从当前已知可达、超过 `clear_radius` 且未被同组占用的前沿中取备用目标；日志 `policy.diagnostics.search` 保留搜索状态与 `fallback`。设为 `false` 则保持无有效目标并由 DWA 制动。
- 既有实现只修改 `core/config.py` 的注册/默认值/校验与 `policies/factory.py` 的构造入口。起始校验记录中的其他 28 份实现文件，包括环境、runner、车辆、感知、preprocessor、Voronoi、DWA、A* 和可视化，SHA-256 均未变化。

参数默认值和运行命令见 [README 的 APF/RRT 说明](README.md#apf-与-rrt-探索策略)。四份示例配置为 [APF Maze](configs/apf_maze_map70.yaml)、[RRT Maze](configs/rrt_maze_map70.yaml)、[APF Outdoor](runs/apf_rrt_smoke/apf_outdoor_Boston_2_map/run_20261017T130050Z_ae6bb4a4/config.original.yaml)、[RRT Outdoor](runs/apf_rrt_smoke/rrt_outdoor_Boston_2_map/run_20261017T130051Z_4076daf5/config.original.yaml)。

### 18.2 短程可视化验证

四次运行使用种子 4、三车、`dt=0.1 s`、实际限速 2.5 m/s、射线雷达 `ray_cells`，开启 A*（未知可通行）与 DWA，每步保存 PNG、结束合成 MP4。每次执行完整 300 步，即 30 秒仿真；每个文件夹保留 301 条日志、301 张 PNG 和 301 帧/10 fps/30.1 秒视频，无碰撞。每次 45 个逐车搜索全部由 APF/RRT 自身找到目标，未触发随机备用目标。

| 地图 | APF 最终覆盖率 | RRT 最终覆盖率 | 视频 |
| --- | --- | --- | --- |
| Maze map70 | 50.84% | 54.20% | [APF](runs/apf_rrt_smoke/apf_maze_map70/run_20261017T130050Z_2de81dcd/exploration.mp4) · [RRT](runs/apf_rrt_smoke/rrt_maze_map70/run_20261017T130051Z_bbcfdcb6/exploration.mp4) |
| Outdoor Boston_2 | 11.56% | 12.86% | [APF](runs/apf_rrt_smoke/apf_outdoor_Boston_2_map/run_20261017T130050Z_ae6bb4a4/exploration.mp4) · [RRT](runs/apf_rrt_smoke/rrt_outdoor_Boston_2_map/run_20261017T130051Z_4076daf5/exploration.mp4) |

[最终状态图](runs/apf_rrt_smoke/final_maps.png) · [覆盖率曲线](runs/apf_rrt_smoke/coverage.png) · [运行/搜索统计](runs/apf_rrt_smoke/report.json) · [核验记录](runs/apf_rrt_smoke/verification.json)。这些运行用于验证接入与产物，不代表长程性能排名；两种策略仍沿用 20 步定期重选目标，没有增加不可达反馈，已知的 `goal_blocked` 和目标反复切换问题仍可能出现。

Python 3.13 / Python 3.8 完整 **114 项测试全部通过**，包括新算法绕障/排斥/搜索预算、RRT 真正树扩展/未知停止/墙与角点/平移缩放坐标、reset、通信去重、严格配置及两算法 A* 开关和渲染一致性。独立审查未发现待处理问题，另执行 3000 次 RRT 随机边扩展检查。实际运行的源码/地图校验、连续日志/PNG、MP4 解码帧数与 2.5 m/s 限速均核验通过；未自动打开视频。

另以原配置重跑 Boston_2 Voronoi + A* 1000 步，覆盖率 27.9960%（显示 28.00%）、无碰撞，与第 16 节文档一致。历史运行目录当前不在工作区，因此未做原逐步日志相等声明；既有组件源码校验与回归测试用于核对行为保留，见 [兼容性记录](runs/apf_rrt_smoke/voronoi_compatibility.json)。

## 19. 目标失败反馈、临时禁选与重新选点

2026-10-17，针对第 18 节 APF Boston_2 运行中 agent 1 在第 31 步停下的问题，用户授权补充三种探索算法共用的目标排除功能。职责划分为：planner 返回导航失败原因，policy 保存逐车目标记忆并决定重新选点，runner 负责回传和限制重试。车辆 agent 的运动、感知和几何属性不承担目标禁选职责。

### 19.1 接口和文件位置

- 新增 `policies/planning/goal_memory.py`：`GoalMemory` 按全局 agent ID 保存目标栅格及禁选到期物理步。目标分配时保存原始栅格编号，避免小数分辨率下浮点坐标反算错一格。
- `policies/planning/voronoi.py`：增加公共 `report_navigation_result(observation, decision, statuses)`，仅接收与当前 episode、观测步、决策版本和目标一致的反馈。`goal_blocked/no_path` 使该车当前目标失效并禁选；`start_blocked` 等其他状态不禁选目标。三种策略通过既有继承关系共用这个接口和生命周期。
- Voronoi 分配与 `frontier_policy.py` 的 APF/RRT 分配在聚类、吸引源构建、候选评分和随机备用目标之前过滤禁选栅格。排除目标不改变测量 free/obstacle 图，不阻止穿过这个空闲位置，不自动传播给其他车辆。
- `runners/simulation.py` 的 `_plan_decision` 复用既有 A* 诊断码，同一观测内最多额外重新选点/规划 4 次，不推进物理。其他车辆保留有效目标；最后一次失败同样禁选，预算耗尽或没有候选时制动，下一步再决策。
- `core/config.py`：公共 `policy.params.goal_rejection_steps: 200`（正整数）。禁选到期后允许重新评估，reset / 新 episode 清空；其他车辆新增测量不会立即清空该车禁选记录。没有改变定期重选目标的规则。

日志新增 `policy.diagnostics.goal_rejections`（agent、目标、原因、观测步和到期步）、`navigation_retries`、`goal_retry_exhausted`，最终执行目标、路径和途经点沿用原字段。A*、DWA、APF/RRT 算法核心、车辆、传感器、地图和可视化实现未修改；既有源码仅修改上述 4 份文件。

### 19.2 同配置 Boston_2 验证

新增可复现配置 [apf_outdoor_Boston_2_map_goal_feedback.yaml](runs/goal_feedback_evaluation/apf_Boston_2_map/run_20261017T133404Z_8d294136/config.original.yaml)，保持原 seed 4、三车、300 步、`dt=0.1 s`、2.5 m/s、A* 未知可通行和 2.3 m 安全距离，只新增反馈功能及显式 200 步禁选配置。原实验产物保留。

- 修改前 APF：第 20 步观测选中 `[276,190.5]`，距已知障碍 `[274.5,192]` 只有 2.121 m，A* 返回 `goal_blocked`；第 31 步 agent 1 制动至静止，后续反复选中该目标。
- 修改后：第 20 步观测立即禁选该目标至第 220 步，并在同一观测内改选 `[261,205.5]`，第 21 步执行时已恢复 `tracking`。初始化至第 20 步的 21 条原日志与修改前完全相同。
- agent 1 的 300 步累计行程 **4.03 → 72.13 m**；结束时仍在移动，速度绝对值约 2.478 m/s。团队覆盖率 **11.56% → 15.54%**，三车均无碰撞。共反馈并替换 4 个目标，禁选期内未重新选择失败目标。
- 新 APF 可视化运行 [run_20261017T133404Z_8d294136](runs/goal_feedback_evaluation/apf_Boston_2_map/run_20261017T133404Z_8d294136/) 保存连续 301 条日志、301 张 800×700 PNG 和 301 帧 H.264/yuv420p MP4，10 fps、30.1 秒；视频未自动打开。
- 另外用最终源码分别运行 Voronoi / RRT 的 Boston_2 300 步无渲染验证：覆盖率 15.66% / 16.09%，分别反馈替换 3 / 9 个目标，三车均无碰撞，所有禁选期内均无失败目标复用。原始/解析配置、metadata、完整日志与摘要保存在各自运行目录；这些结果用于验证接口，不用于算法排名。

[修改前后最终地图](runs/goal_feedback_evaluation/before_after.png) · [agent 1 速度和团队覆盖率](runs/goal_feedback_evaluation/motion_and_coverage.png) · [APF 视频](runs/goal_feedback_evaluation/apf_Boston_2_map/run_20261017T133404Z_8d294136/exploration.mp4) · [三算法运行与反馈记录](runs/goal_feedback_evaluation/report.json) · [核验记录](runs/goal_feedback_evaluation/verification.json)。

### 19.3 回归与范围

Python 3.13 / Python 3.8 完整 **124 项测试全部通过**，包括三算法换点、其他车辆目标保持、目标全部耗尽、禁选过期、episode/reset、过时反馈、非连续通信组的全局 agent ID、真实 A* 安全目标拒绝后同观测换点、重试预算，以及 0.1/0.2/0.3 米分辨率与平移原点下的栅格身份回归。独立审查发现的小数坐标问题已修复并复审通过，无待处理发现。

关闭 A* 的 Voronoi/APF/RRT 三组各 60 步与本轮修改前保存的 61 条日志逐条相等；最终三个运行的源码与地图 SHA-256、连续日志、限速、禁选有效期、APF PNG 数和视频解码帧数均核验通过。本轮只补充导航失败的反馈闭环，没有增加 DWA 长时间无进展反馈、预先过滤全部安全目标或改变目标保持策略，因此其他类型的停滞仍可能出现。

## 20. 三种 Planning-based 算法 Outdoor 同图 5000 步评测

2026-10-17，用户确认每种算法运行 5000 个物理步（原“5000k”已澄清）。本次仅新增配置与运行产物，复用第 19 节已通过 Python 3.8/3.13 完整 124 项测试的源码，没有修改算法、框架或地图。

三组统一使用 Boston_2_map、seed 4、相同自动初始状态、三车、dt=0.1 s、360 束/20 m raycast_2d 雷达与 ray_cells 空闲量测、2.5 m/s 实际限速、A*（未知同代价可通行）+ DWA、2.3 m 安全距离及 200 步失败目标禁选。各策略保留自身参数；RRT min_cluster_size=1，Voronoi/APF=5。termination_coverage=1.0 用于取消 95% 提前结束，三组均完成 5000 步并以 max_steps 结束。

配置：[Voronoi 5000 步](configs/voronoi_outdoor_Boston_2_map_astar_5000.yaml)、[APF 5000 步](configs/apf_outdoor_Boston_2_map_astar_5000.yaml)、[RRT 5000 步](configs/rrt_outdoor_Boston_2_map_astar_5000.yaml)。

| 算法 | 1000 步覆盖率 | 3000 步覆盖率 | 5000 步覆盖率 | 失败目标排除次数 | 碰撞 | 视频 |
| --- | --- | --- | --- | --- | --- | --- |
| Voronoi | 32.10% | 72.76% | 98.05% | 66 | 无 | [MP4](runs/outdoor_planning_5000/voronoi_Boston_2_map/run_20261017T134332Z_a9f102d9/exploration.mp4) |
| APF | 34.95% | 70.75% | 97.14% | 139 | 无 | [MP4](runs/outdoor_planning_5000/apf_Boston_2_map/run_20261017T134332Z_89f5da22/exploration.mp4) |
| RRT | 34.62% | 70.87% | 91.94% | 192 | 无 | [MP4](runs/outdoor_planning_5000/rrt_Boston_2_map/run_20261017T134332Z_7792218e/exploration.mp4) |

每组保存 reset 及逐步 PNG 共 5001 张，5001 条日志及 5001 帧 H.264/yuv420p 视频；视频 800×700、10 fps、500.1 秒（8 分 20.1 秒）。三组共 15003 张图片，原始/解析 YAML、metadata、完整日志和摘要保存在各自 run 目录。视频未自动打开。

[最终地图对照](runs/outdoor_planning_5000/final_comparison.png) · [覆盖率与累计行程](runs/outdoor_planning_5000/coverage_and_travel.png) · [完整逐车/目标失败统计](runs/outdoor_planning_5000/report.json) · [核验记录](runs/outdoor_planning_5000/verification.json) · [前 300 步一致性](runs/outdoor_planning_5000/prefix_verification.json)。

三组结束时九辆车均仍在移动，最后一次超过 1 mm 位移的物理步均为 5000。Voronoi 的 agent 1 中途曾连续 288 步（28.8 秒）每步位移不超过 1 mm，之后恢复；该段原因本轮未专项定位，不能把目标失败反馈解释为已消除所有停滞。三组同观测重试预算耗尽次数分别为 1/0/2；最终执行计划状态均为 tracking。

逐组核验了连续步号、PNG 文件集合、视频实际解码帧数/尺寸/帧率/时长、2.5 m/s 限速、禁选冷却期内未重复执行失败目标、相同初始状态及公共配置、metadata 源码/地图校验和本轮开始前的输入 SHA-256。三组前 300 步与第 19 节对应运行的事件一致，仅旧第 300 步的结束字段改变。源码与已验证版本相同，本轮没有重复执行未改动的测试套件。结果是单地图、单种子的本次表现，不代表跨地图的算法排名。

## 21. 启动配置去重

2026-10-17，按用户要求，`configs/` 从 24 份缩减为 9 份，删除同一算法/场景的不同地图、感知版本和步数重复配置共 15 份。已有组合各保留一份：Voronoi 的 Maze/Random3/Indoor/Outdoor，APF 与 RRT 的 Maze/Outdoor，另保留一个 scripted Maze 固定控制示例。当前清单及启动入口见 [README](README.md#运行)。

Maze 保留 map70，Random3 保留 map71，Indoor 保留 Hometown，三种算法的 Outdoor 均保留刚完成评测的 Boston_2 5000 步 A* 配置。保留文件的参数与 SHA-256 均未改变；源码、地图和实验运行目录未修改。文档的当前启动入口已同步更新，历史参数仍可查看对应运行目录中的配置快照。

清理后 9 份 YAML 均通过现有配置加载、参数及地图资源校验，算法/场景组合无重复。没有新增算法行为或测试。

## 22. RRT Maze 固定测试集评测与后台启动

2026-10-17，按用户要求修改现有 `configs/rrt_maze_map70.yaml`，新增薄的 `runners/evaluation.py` 批量入口、evaluate 配置校验与 CLI 分派，继续复用原生 `run_simulation`；未修改环境、RRT 或 DWA 算法实现。

测试集 `testset/Final_testdata_mazes_test.pt` 包含 text_set=(1000,3,4)、test_id=(1000,)；ID 0..9 映射到 Maze map70..map79，按原顺序使用测试集中的后轴坐标、速度及朝向，1000 组均通过位置和初始碰撞间距预检。`evaluation.start_index/max_episodes` 支持确定的测试窗口，默认从 0 开始跑全部样本，每组 seed=4+数据集索引。

按用户指定的 `yaml/random_ft.yaml` 映射数值参数：每组最多 30×30=900 个物理步、30 步重选、dt=0.1、三车、6 m/s、12 m legacy 雷达、通信距离 8000 m、DWA 3×25 采样和 3 步预测、collision_threshold=0.75、clearance_distance=2.25、obstacle_weight=100。RRT 使用旧代码根据 random YAML 文件名选择的参数分支：clear/cluster/utility=10/10/10、expand=30、iterations=2000、candidates=100、均匀采样。场景、算法、评测模式按用户要求覆盖旧 YAML 中的 Random3/APF/训练模式；A*、PNG 和视频均关闭。

当前迁移后的 RRT/DWA 保留已有安全及评分逻辑，与旧版未知端点 RRT、终点对数间距 DWA 不声明逐位一致；运行使用 CPU 和已有 PyTorch 1.9 环境，没有新增强制依赖或安装包。完整参数对齐与差异记录随启动文件保存在结果根目录。

根目录按批次保存源/解析配置、测试集 SHA-256、逐样本 episodes.jsonl 和逐组原子更新的 summary.json；每个样本子目录保存独立配置、原生逐步日志、metadata 和摘要。单组运行异常记录失败后继续，最后一组同样落盘，指标仅报告实际可从日志计算的覆盖率、85%/95% 首达步、行程、奖励与碰撞，不伪造旧版 overlap 指标。

验证：新增 14 项配置/测试集/批量入口测试，Python 3.13 与 Python 3.8 完整 138 项测试均通过，无跳过；独立审查未发现待处理问题。使用真实 .pt 前两组各 2 步的启动探针通过，初始状态与 map73/map74 对应，三车均有有效目标，无 A*/图片/视频。全部后台任务只做启动确认，不持续监控。

后台进程 PID：`2418704`。启动日志：[launch_20261017T143719Z.log](runs/rrt_maze_testset/launch_20261017T143719Z.log)。

实际评测目录：`runs/rrt_maze_testset/eval_20261017T143728Z_e8790df5`。启动检查时已读取全部 1000 个样本，首组完成、无报错；这不是完整评测完成声明。启动信息、PID 与参数对齐记录均位于 `runs/rrt_maze_testset/`。


## 23. P3 四场景采集与落盘核验（历史 schema1，已被第24节替代）

本节记录初版融合输入/填充障碍 GT，仅保留追溯。当前采集配置已输出 schema2，各车独立三通道历史和边界 GT，不能把本节旧目录作为修正后的训练数据。

2026-10-18，Voronoi 分别在 Maze、Random3、Indoor、Outdoor 各运行 5 张地图，每图 1 个 episode，最多 1000 物理步；达到 95% 覆盖率可提前结束。前三类沿用对应配置关闭 A*，Outdoor 沿用 A* 允许未知通行。采样间隔 20 步，gamma=.6，min_return=-100，验证专用最低覆盖率 0；三车全通信。Indoor 使用 133×133、0.1m 工作区覆盖所选五图，不运行时读取真值自动改变 planner 参数。

| 来源 | 地图 | 保存联合样本 | 有效车辆目标标签 | 结果 |
| --- | --- | --- | --- | --- |
| Maze | map70–74 | 244 | 662 | 5/5 完成，无碰撞 |
| Random3 | map70–74 | 250 | 750 | 5/5 完成，无碰撞 |
| Indoor | Hometown、Hainesburg、Hillsdale、Hominy、Haxtun | 171 | 400 | 5/5 完成，无碰撞 |
| Outdoor | Austin_0/1、Boston_0/1/2_map | 250 | 709 | 5/5 完成，无碰撞 |

总计 915 条联合样本、2521 个有效车辆标签；所有压缩样本和独立 GT 共 5,880,907 bytes（约 5.61 MiB），不含 JSONL 审计日志和 PNG。每图保存最后 2 条保留样本的 A+1 预览，共 40 张；每张为三车 input 加 GT，车辆位置/目标是绘图叠加，未烧进静态 occupancy 数组。

- [四场景总览](runs/collection_validation/inputs_gt_overview.png)
- [Maze 五图](runs/collection_validation/maze_inputs_gt.png)、[Random3 五图](runs/collection_validation/random3_inputs_gt.png)、[Indoor 五图](runs/collection_validation/indoor_inputs_gt.png)、[Outdoor 五图](runs/collection_validation/outdoor_inputs_gt.png)
- [完整数据报告](runs/collection_validation/report.json)、[落盘核验](runs/collection_validation/verification.json)、[核验/预览重建脚本](runs/collection_validation/verify_and_preview.py)

逐条回读所有保存文件，与真实 steps.jsonl 独立核对采样步/下一步、状态、第一步控制、最终目标/有效性、区间奖励、Return、终止/截断和训练 mask；检查完整原栅格、静态/动态分离、无原始点云、GT 每图一次和无临时 staging。仿真及采集源码校验与实际运行一致；之后仅调整预览底部留白并从保存样本重绘，report 单独记录重绘 renderer 校验，不篡改运行 metadata。

回归：Python 3.13 和 3.8 各 150 项（146 通过、4 项可选 FFmpeg 视频检查因当前环境缺少工具跳过）；包括关闭/开启采集逐步日志完全一致、字面量 Return、尾段真实 next_state、无效/碰撞车辆 mask、重复地图 reset 与 GT 复用、稀疏 GT 未知、APF/RRT 共用入口、CLI 配置块分派和旧评测兼容。独立审查未发现重要缺陷。日志为 [Python 3.13](runs/collection_validation/tests_python313.log) / [Python 3.8](runs/collection_validation/tests_python38.log)。

全通信下三车历史静态地图相同是预期结果；动态观测仅属于对应车辆。Outdoor GT 的灰色细洞来自源地图未标注单元，应作为未知标签屏蔽，不能当成真值障碍或已知空闲。当前结果用于数据格式/落盘检查，不是跨算法性能排名，也没有重新跟踪此前的 RRT Maze 后台评测。


## 24. 独立三通道历史与边界 GT 修正（schema2，画板后续见第25节）

2026-10-18，用户检查初版样本后指出三车 input 相同，核对 TaskExp 发现采集不应提前 merge；同时要求 GT 只标边界，避免填充整块 obstacles。本轮仅修改数据层、样本预览和相关回归；不修改 policy 的通信融合、算法、感知、车辆、奖励或执行循环。

- input:uint8[A,3,X,Y]，通道0为自身累计空闲、通道1为自身累计观测边界，均用0/1；通道2为车辆当前后轴位置单元，自身2、直接可通信邻居1。
- collector 复制工作区配置后强制 sharing:none；policy 仍按 YAML 的 sharing:connected 运行，两个状态所有者互不影响。
- GT:uint8[X,Y] 仅由源 freespace 与 boundary 生成，空闲1、边界2，其余0；不填充障碍物内部，也不把内部当成空闲。GT==0 在后续训练中应屏蔽。
- 新写入数据/地图 metadata/GT 为 schema2，YAML 版本仍为1；loader 按数据版本识别新三通道和旧融合占据图，旧目录不覆盖、不自动转换。旧 schema1 结果只作历史追溯。

四份采集 YAML 现在指向 runs/collection_individual_boundary/{scene}，按原五张地图、原 seed 和参数重新运行，每图最多1000步；达到95%覆盖率可以提前结束。20/20 完成且无碰撞，共915条联合样本、2521个有效车辆标签；压缩样本与GT共5,671,935 bytes（约5.41 MiB），未保存原始点云。

| 来源 | 地图数 | 联合样本 | 有效车辆标签 |
| --- | --- | --- | --- |
| Maze | 5 | 244 | 662 |
| Random3 | 5 | 250 | 750 |
| Indoor | 5 | 171 | 400 |
| Outdoor | 5 | 250 | 709 |

所有20次新旧 steps.jsonl 逐字节相同，证明修正未改变轨迹、目标、控制或奖励。按实际控制重新执行原生环境，为全部915条保存样本独立累计各车传感器 free/obstacle 量测，逐项匹配通道0/1；验证通道2只含自身/直接可通信邻居、dynamic只含当前本车量测、GT边界恰等于源boundary栅格、区间奖励/Return/下一状态/终止标记与日志一致。源码校验与全部实际运行匹配。map70最后样本三车自身空闲单元数1966/2769/1478，GT边界1396格；障碍物内部已不填充。

- [map70 同一时刻新旧对照](runs/collection_individual_boundary/map70_before_after.png)：上为历史融合图/填充GT，下为当前独立历史/边界GT。
- [四场景总览](runs/collection_individual_boundary/inputs_gt_overview.png)
- 各五图：[Maze](runs/collection_individual_boundary/maze_inputs_gt.png)、[Random3](runs/collection_individual_boundary/random3_inputs_gt.png)、[Indoor](runs/collection_individual_boundary/indoor_inputs_gt.png)、[Outdoor](runs/collection_individual_boundary/outdoor_inputs_gt.png)
- [报告](runs/collection_individual_boundary/report.json)、[逐项验证](runs/collection_individual_boundary/verification.json)、[重放核验与绘图脚本](runs/collection_individual_boundary/verify_and_preview.py)

Python3.13与3.8各153项测试，149项通过、4项可选视频检查因缺FFmpeg/ffprobe跳过。15项采集回归覆盖三通道、全通信下独立历史、邻居位置mask、障碍内部不填充、旧schema1原样读取、时序/Return/筛选/reset/CLI等；独立审查无待处理重要问题。日志：[Python3.13](runs/collection_individual_boundary/tests_python313.log)、[Python3.8](runs/collection_individual_boundary/tests_python38.log)。具体实现范围与兼容说明见 [修正记录](plans/phase3_individual_boundary.md)。


## 25. 每图 metadata 尺寸与自动采集画板

2026-10-18，用户要求记录每张地图的实际 size，并让画板随当前地图变化、留1米余量。本轮明确采用每侧至少1米（长宽合计至少增加2米），再按配置栅格对齐向外取整。

修改收敛在 data/collection.py：从 PointCloudMap.bounds 获取本图物理边界，生成采集私有 origin/shape，沿用 policy.preprocessor.resolution 和栅格对齐参考。input 与 GT 使用同一画板，状态和目标仍是原世界坐标。环境、规划工作区、通信融合和算法参数不修改；不同地图长宽不同，后续网络组 batch 的 padding/resize 属于数据适配层。

地图 maps/<name>/metadata.json 和每个 run 的 data/metadata.json 均记录：

- map_size_m:[width,height]：地图物理尺寸，含 map_resolution 半格边距。
- map_bounds:[xmin,xmax,ymin,ymax]：物理边界，单位米。
- canvas_padding_m:1.0：各边最小外扩值；实际边距可因栅格取整略大。
- origin/shape/resolution：实际保存画板的世界原点、[X,Y]格数和米/格。

当前五张 Indoor 地图实际结果（显示值四舍五入）：

| 地图 | 地图物理尺寸/m | GT/input 画板格数 | 画板物理尺寸/m |
| --- | --- | --- | --- |
| Hometown | 8.5×8.5 | 106×106 | 10.6×10.6 |
| Hainesburg | 13.2×13.2 | 154×154 | 15.4×15.4 |
| Hillsdale | 11.3×11.3 | 134×134 | 13.4×13.4 |
| Hominy | 7.7×7.7 | 99×99 | 9.9×9.9 |
| Haxtun | 8.4×8.4 | 106×106 | 10.6×10.6 |

新增负坐标/矩形地图及 metadata 回归。独立审查发现小数分辨率下 float32 平移运算会使格边界点错一格，已在私有 _CollectionPreprocessor 中使用 float64 原点，确保历史栅格、GT、动态点和位置通道都按保存的 origin/resolution 一致换算；规划端保留原计算。新增0.1米精度的字面量坐标回归，独立0.1/0.2探针复核通过。

四份采集 YAML 现在输出至 runs/collection_map_canvas_verified，重新完成四场景各5图、共915条联合样本和2521个有效车辆目标标签，压缩数据/GT为5,675,967 bytes。所有20份新旧 steps.jsonl 完全一致；全部915条样本通过独立传感器重放、边界GT、实际奖励/Return/下一状态、map_size与元数据一致性、每边余量>=1m、源码校验和输入/GT画板一致性检查。预备的 collection_map_canvas 目录已标明被替代，不作最终数据使用；旧两轮产物保留追溯。

- [当前 Indoor 五图预览](runs/collection_map_canvas_verified/indoor_inputs_gt.png)、[四场景总览](runs/collection_map_canvas_verified/inputs_gt_overview.png)
- [Hometown metadata 示例](runs/collection_map_canvas_verified/indoor/collect_20261018T125948Z_d96ecd2c/maps/Hometown/metadata.json)
- [报告](runs/collection_map_canvas_verified/report.json)、[验证](runs/collection_map_canvas_verified/verification.json)、[核验脚本](runs/collection_map_canvas_verified/verify_and_preview.py)
- [Python3.13测试日志](runs/collection_map_canvas_verified/tests_python313.log)、[Python3.8测试日志](runs/collection_map_canvas_verified/tests_python38.log)：各156项，152通过、4项可选视频检查因缺FFmpeg/ffprobe跳过；采集回归18项。

实施边界和核验步骤见 [记录](plans/phase3_map_canvas.md)。此功能保证本图采集画板的范围，规划器自己的 YAML 工作区仍须适配所用地图，不能用采集侧自动扩展替代规划配置。

## 26. 精简采集产物，保留每图 GT

用户确认 GT.npz 是训练监督矩阵后，保留 maps/<name>/GT.npz 每图一份；不把 GT 重复塞进所有样本。各地图 JSON 的尺寸、坐标、归一化和源文件 SHA-256 合并到批次 metadata.json 的 maps 字段，编码/通道约定集中放在 dataset 字段。

后续 collection 的 episodes/episode_<index>_map<name>/ 仅有 step_<t>.npz，去掉 episode.yaml、run_... 层级和每回合的配置、metadata、steps.jsonl、summary 副本。逐回合状态、初始状态、seed 和过滤计数仍在批次 episodes.jsonl；进度在 summary.json。预览集中在 previews/<episode>/，可选仿真帧/视频集中在 visualizations/<episode>/。采集和评测共用指标累计逻辑，采集从实时状态计算奖励、行程和覆盖率首达步，评测仍从原生逐步日志归约。

样本增加 map_name 用于关联集中元数据，保持 schema2 输入/GT 语义和原坐标不变。load_sample / load_sample_metadata 兼容历史 schema1/2 的 per-run 目录；携带 metadata 和 maps 整体移动批次后仍能读取。旧批次不原地改写。完整新目录见第8.3节。

实测用相同 Hometown 地图、seed4、Voronoi 参数运行1000步，保存50条联合样本、81个有效车辆目标，覆盖率79.3772%。除新增 map_name 外，所有旧样本字段逐元素一致，初始状态及全部统计也一致。新完整批次422,886 bytes；旧单个 episode 目录即1,535,979 bytes。元数据、GT、预览和样本均已检查，未留下 .pending。

- [精简批次](runs/collection_compact_validation/indoor/collect_20261018T145342Z_b4dc6e26/)、[集中元数据](runs/collection_compact_validation/indoor/collect_20261018T145342Z_b4dc6e26/metadata.json)
- [Hometown 样本预览](runs/collection_compact_validation/indoor/collect_20261018T145342Z_b4dc6e26/previews/episode_000000_mapHometown/step_000980.png)、[逐项验证](runs/collection_compact_validation/verification.json)
- [Python3.13测试](runs/collection_compact_validation/tests_python313.log)、[Python3.8测试](runs/collection_compact_validation/tests_python38.log)：各158项，154通过、4项因缺可选 FFmpeg/ffprobe 跳过。覆盖精简目录、跨地图 GT 关联、整体移动、历史布局、真实后续状态/奖励/Return及评测兼容。独立只读审查未发现待修复问题。


## 27. Maze 学习策略初次接入（评测参数后续见第28节）

已按用户批准的方案，将旧VDA2C训练所得vit_crossatt权重接入现有PolicyDecision(goals)边界。模型本体在models/vit_crossatt.py，权重读取在models/checkpoint.py，输入适配在policies/preprocessors/vit_crossatt.py，调度在policies/learned/vit_crossatt.py。factory/config增加注册；simulation仅转发现有VehicleSpec并记录模型provenance，不新增runner或环境步进。

权重目录checkpoints/checkpoint_maze只有checkpoint-9900和params.json（另有tune元数据）。读取时只解码完整权重字典之前的NumPy/NoFilter白名单对象，停止于训练类之前，避免导入旧Ray/MARLlib。188个权重明确分为120个actor张量与68个训练张量；所有actor键/形状严格匹配，未静默保留随机初始化。模型以eval/no_grad执行，顺序评测共享只读模型缓存，各episode独立reset观测历史。

旧Agent的注释与实现有差异：实际img[3:]是居中局部图。新适配器复用PointCloudGridPreprocessor(sharing:none)维护自身历史，free/boundary编码0.5，自身车中心3x3标记0.8、通信邻居车身标记0.5；125格世界画板外部边界通道0.5，按后轴位置裁124格再双线性缩放到128。沿用旧mean=[0.0474,0.171,0.0007]、std=[0.4430,0.3323,0.7]。局部转换只发生在模型边界，原生采集仍保存世界全局图；不把融合图或GT当作模型观测。

邻居patch和自身使用同一加载encoder，公共self-attention编码每车只计算一次；通信mask阻止断连车辆图像进入cross-attention。全断连时跳过跨车残差以避免全masked softmax产生NaN；部分连通和全断连均已验证隔离。区域head输出64个logits，连续head的前2维是Gaussian均值；确定性argmax+均值、按旧[-1,1]裁剪，使用125/16区域尺度与后轴平移解码成世界目标。每20个物理步更新一次目标；DWA依旧每步执行。当前限定3车Maze、125x125/1m/零原点，A*关闭；尚未给该学习策略开放collection、A*或训练。

证据：直接执行旧源文件中原类/函数的AST（不导入其训练依赖），分别在Python3.8/PyTorch1.9和Python3.13/PyTorch2.9验证真实观测、合成输入与全区域masked输入；两端logits、局部图转换、目标解码的最大绝对误差均为0。此对齐针对同输入数值；实际探索由当前平台感知、历史规则、运动和DWA产生。

从指定固定测试集选择map70/index2和map71/index8，均运行1000个物理步，legacy传感器、三车、DWA限速2.5m/s、A*关闭，每20步保存PNG：

| 地图 | 覆盖率 | 碰撞 | 帧数 |
| --- | --- | --- | --- |
| map70 | 91.9849% | 三车均无 | 51 |
| map71 | 83.8545% | 三车均无 | 51 |

全部测试集1000组初始状态已校验；同一.pt经共享batch runner做了前2组/2步的真实启动探针，2/2完成、0失败。初版配置configs/vit_crossatt_maze_map70.yaml覆盖全部1000组，map_names保持map70..79原顺序，每组最多1000物理步（该参数现已被第28节替代），确定性推理、不保存评测PNG/视频；结果目录runs/vit_crossatt_maze_testset，沿用原逐组日志/配置/metadata/summary布局。后台启动信息会在该目录保存PID、命令、配置/源码/权重/测试集哈希和日志路径。

- [两图预览](runs/learned_maze_validation/maze_preview.png)、[实际运行报告](runs/learned_maze_validation/runs_report.json)
- [PyTorch1.9数值对齐](runs/learned_maze_validation/legacy_python38.json)、[PyTorch2.9数值对齐](runs/learned_maze_validation/legacy_python313.json)、[复核脚本](runs/learned_maze_validation/verify_legacy.py)
- [Python3.8测试](runs/learned_maze_validation/tests_python38.log)、[Python3.13测试](runs/learned_maze_validation/tests_python313.log)：各166项，162通过、4项缺少可选FFmpeg/ffprobe跳过。独立审查无阻塞发现；另验证部分通信隔离、权重读取不导入训练框架，以及禁止torch导入时传统三策略仍可构建。

正式评测已启动：PID `2796468`，批次 [eval_20261018T191047Z_f7014075](runs/vit_crossatt_maze_testset/eval_20261018T191047Z_f7014075)，启动日志 [launch_20261018T191034Z.log](runs/vit_crossatt_maze_testset/launch_20261018T191034Z.log)。启动确认时首组完整1000物理步完成、已完成1组/共1000组、失败0；此处仅记录后台启动成功，不宣称整批已完成。


## 28. 学习策略评测基本参数对齐 yaml/maze.yaml

用户要求评测基本设置与原Maze YAML一致，并明确要求结束旧评测。旧PID2796468已SIGTERM停止；旧批次eval_20261018T191047Z_f7014075在停止时完成10/1000组，summary标记stopped，launch记录标记stopped_superseded，已有结果保留。后续应使用本节对齐后的新批次。

仍修改同一份configs/vit_crossatt_maze_map70.yaml，不增加重复启动配置，不修改模型/环境/runner/DWA源码。设置逐项来自yaml/maze.yaml，原YAML只读：

| 设置 | 当前评测值 / 来源 |
| --- | --- |
| 场景与地图格 | Maze，map_resolution=1m，网络区域8×8 |
| 车辆 | 3车，length=1.5m、width/wheelbase=1m、geometry_resolution=5 |
| 运动 | DT=0.1s、max_speed=8m/s、max_a=2m/s²、默认max_sa=π/3 |
| 感知与通信 | legacy雷达10m、通信800m、collision_threshold=0.75m、use_all_points_collision=false |
| 决策与时限 | local_step=20对应replan_interval=20；max_global_step=30对应600物理步（60s仿真） |
| DWA采样 | vel_resolution=3、delta_resolution=25对应3个加速度样本/25个转角样本 |
| DWA距离与代价参数 | multi_para=4×collision_threshold0.75=clearance_distance3m；obstacle_weight100；prediction_steps3来自旧env_v8.py的DWA默认sim_step=3；无附加safety_margin |
| 设备 | actor使用CUDA，外部环境探测NVIDIA L20可用；环境/DWA沿用当前NumPy CPU实现 |
| 评测覆盖项 | 沿用户指定Final_testdata_mazes_test.pt的1000组状态、map70..79；不按原is_train:true/训练地图0..69采样；A*及可视化关闭 |

时间上限按配置表达的30次决策预算实现600步；旧环境使用Steps>max_global_step且在物理循环内检查，可能额外执行第601步，不复制该越界。DWA仍为平台现有硬间距与线性clearance评分，旧DWA使用端点对数惩罚；本轮对齐基本数值参数，不声称完整复刻旧控制轨迹。当前goal_tolerance/reached_radius保留平台值，两者在原YAML中无显式对应字段。

[逐项参数映射](runs/learned_maze_validation/maze_parameter_alignment.json)记录原YAML/新配置SHA-256、新旧数值、评测覆盖项和实现边界。先用新CUDA配置完整跑一组确认设备/日志/时限，成功后从index0重新后台启动正式1000组。

对齐后的CUDA探针：map73/index0在423步达到95.0790%覆盖率，无碰撞；随后正式重启PID `2803158`，批次 [eval_20261018T192218Z_d088656f](runs/vit_crossatt_maze_testset/eval_20261018T192218Z_d088656f/)，[启动日志](runs/vit_crossatt_maze_testset/launch_20261018T192211Z.log)。启动确认时已完成11组、失败0，后续留在后台运行，不将启动快照作为最终评测结果。新批次首组解析配置、CUDA模型provenance及原YAML/新配置/源码SHA均核验通过。


## 29. 精简 evaluation、Random 权重与碰撞调参

评测继续复用 `runners/batch.py` 和 `run_simulation` 的物理循环，沿用采集已使用的 `_EpisodeMetrics` 实时累计指标。评测默认不再生成 `episodes/`、逐组 YAML/metadata/summary 副本，也不写逐步日志；批次根目录仅保存 `config.original.yaml`、`config.resolved.yaml`、`metadata.json`、`episodes.jsonl`、`summary.json`。开启可视化时，在 `visualizations/episode_<index>_map<name>/` 直接保存 PNG 和 exploration.mp4。`evaluation.save_step_logs: true` 可额外生成 `step_logs/<episode>.jsonl`。省略逐步状态、控制、目标和诊断会失去事后逐步复盘能力，但指标、初始状态、seed和地图映射仍保留。

metadata 的 provenance 集中保存软件版本和启动时的源码哈希，maps 保存各图归一化及文件哈希，policy_model 保存模型/params哈希、训练场景与设备。批次内同名地图或模型来源变化会明确失败，不覆盖早期样本的来源。精简前后真实运行的指标与可选完整日志已验证一致；独立 simulate、collection 和历史 `_episode_summary` 读取保持兼容。旧评测结果不自动搬迁或删除。

新增 [vit_crossatt_random3_map71.yaml](configs/vit_crossatt_random3_map71.yaml)，使用 checkpoint_random/checkpoint-8100 及 Final_testdata_randoms_test.pt 的1000组固定状态，test_id0..9映射到map71..80。原 yaml/random.yaml 的活动列表是训练图，注释中的map71..80为测试图。复用同一3车ViT actor、输入转换、目标解码和DWA；加载时检查checkpoint训练场景与environment.scene一致，防止误用Maze权重。基本参数：6m/s、加速度2m/s²、dt.1、legacy雷达12m、通信8000m、碰撞阈值.75m、30步决策、最多900物理步、A*关闭。图片每5步一帧并补存结束帧，10fps MP4。

首次严格采用旧DWA3步默认值时，map80/index0的agent2在第350步碰撞。接触点[31,26]在第36步就已被观测；DWA直到输入第347步才紧急刹车，此时速度4.392m/s、距障碍1.610m，而按当前离散动力学直线刹停还需5.043m。原因是0.3秒预测过短，进入了来不及制动的状态，不是障碍点云缺失。详见 [collision_diagnosis.json](runs/learned_random_validation/collision_diagnosis.json)。

仅拉长为10/30步会在部分地图引入停滞：map73同一CPU固定初态从3步的88.93%降至10步的12.48%。用户随后明确选择 **prediction_steps:5（0.5秒）**；只修改Random的DWA预测步数，车辆/传感器/阈值与框架代码保留。5步CPU复核：原碰撞map80在614步达到95.01%，无碰撞；map73覆盖71.07%，三车无碰撞。该结果属于特定初态的调参验证，不能保证所有测试组无碰撞，也不作为算法排名。原yaml/random.yaml没有直接暴露DWA预测步数，它来自旧env_v8.py的默认sim_step=3；此处安全调参例外明确记录于 [参数映射](runs/learned_random_validation/parameter_alignment.json)。

全部1000组初始位置与10张地图已通过原生出生点及碰撞间距校验。最终5步配置在10张图各选一组（30辆车）检查，全部无碰撞；原碰撞案例的CUDA视频复跑同样在614步达到95.0129%、无碰撞，保留124张PNG及124帧MP4。精简评测源码已通过独立只读审查；Python3.8/PyTorch1.9与Python3.13/PyTorch2.9各173项全部通过，包含真实视频集成。详见 [verification.json](runs/learned_random_validation/verification.json)。抽样通过不意味着对全部初态给出无碰撞保证，正式评测仍保留失败结果。

正式1000组评测已后台启动，PID `2952963`，批次 [eval_20261019T033323Z_9fdccd32](runs/vit_crossatt_random3_testset/eval_20261019T033323Z_9fdccd32/)，[日志](runs/vit_crossatt_random3_testset/launch_20261019T033246Z.log)、[启动manifest](runs/vit_crossatt_random3_testset/launch_20261019T033246Z.json)。启动确认时完成27组、运行异常0、观测到的碰撞组0；这只是启动快照，尚未宣称1000组全部完成。[首组视频](runs/vit_crossatt_random3_testset/eval_20261019T033323Z_9fdccd32/visualizations/episode_000000_mapmap80/exploration.mp4)位于每组独立可视化目录，默认不自动打开。旧Maze结果保留，未被本轮目录调整迁移或删除。


## 30. 跨场景权重与整图缩放适配

用户明确取消训练场景与运行场景一致的要求，并指定：已知地图长宽，将观测历史整图缩放到125×125，随后平移居中；生成目标后逆投影回原坐标。配置与checkpoint不再限制训练场景名称；继续检查网络结构、三车维度、8×8动作区域及全部actor张量。启动日志显示checkpoint路径、training_scene和runtime_scene，metadata.policy_model保存权重与params来源/哈希。

在vit_crossatt输入层新增 `policy.preprocessor.fit_map`，默认false以保持现有Maze/Random流程，跨场景示例为true。runner经factory只传地图bounds/resolution，不传GT点云；适配器按原生分辨率创建覆盖已知边界的独立观测历史，先将各车历史图缩放到125²，再按后轴位置平移/裁剪，最后沿用124→128图像及旧归一化。缩小采用最大池化保留细障碍边界，放大采用最近邻，压缩冲突时障碍优先。位置通道中的车体仍从实际世界几何绘制后一起缩放，环境/DWA始终使用原世界坐标与物理参数。

坐标变换为u=(x-xmin)×125/Lx、v=(y-ymin)×125/Ly。矩形地图两轴独立缩放；目标解码把网络局部位移分别乘Lx/125与Ly/125后加世界后轴坐标，相当于撤销居中和整图缩放。支持负坐标原点与不同长宽，目标允许按原网络约定投到地图外，DWA根据实际观测处理；不裁剪成伪造的地图内目标。碰撞后越过地图边缘的车辆保留真实世界状态、无效目标和有限输入图，不产生越界索引或伪造空闲格。

元数据新增policy_input：独立simulate位于metadata根字段，evaluation集中在metadata.maps[map_name].policy_input，保存world_bounds、native_shape/native_resolution、world_per_model_cell、world_to_model_scale及重采样方式；模型provenance不随地图重复或改变。固定测试集跨不同地图时，每组新建适配器并更新变换，history仍逐车独立。传统策略、公共pointcloud_grid、数据采集格式及已有Maze/Random配置不改。

新增启动文件 [vit_crossatt_indoor_Hometown.yaml](configs/vit_crossatt_indoor_Hometown.yaml) 与 [vit_crossatt_outdoor_Boston_2_map.yaml](configs/vit_crossatt_outdoor_Boston_2_map.yaml)，使用Random权重、fit_map:true、CPU推理、DWA5步、A*关闭；车辆/雷达/局部规划限速与距离继承平台对应场景基线。支持simulate和同一evaluation入口。尚未提供正式Indoor/Outdoor全量测试集；验证时在runs/learned_cross_scene_validation中分别生成两组固定初态测试集，不能当作正式泛化评测。

实际CPU固定初态验证（每图200步）：

| 场景 / 地图 | 覆盖率 | 碰撞 |
| --- | --- | --- |
| Indoor / Hometown | 57.93% | 三车均无 |
| Indoor / Hainesburg | 47.81% | 三车均无 |
| Outdoor / Boston_2 | 10.31% | 三车均无 |
| Outdoor / Austin_0 | 7.87% | 三车均无 |

[Indoor报告](runs/learned_cross_scene_validation/indoor/verification.json)、[Outdoor报告](runs/learned_cross_scene_validation/outdoor/verification.json)记录完整指标与实际变换。Hometown每模型格约0.068m，Boston_2为2.316m；相同模型位移按场景比例还原。[Hometown输入/世界目标](runs/learned_cross_scene_validation/indoor/Hometown_inputs.png)、[Boston_2输入/世界目标](runs/learned_cross_scene_validation/outdoor/Boston_2_map_inputs.png)供核对。低步数结果用于确认适配、坐标及runner可用性，不代表已验证跨场景探索质量。

回归覆盖负原点/矩形变换与逆变换、薄墙保留、私有历史/生命周期、边缘碰撞、跨场景固定测试集和日志/元数据。独立审查发现并修复两项边缘问题：射线栅格因ceil舍入可能多出地图外一列，fit适配只使用已知世界边界内的量测；位置标记两端均夹到合法切片范围，避免碰撞后图外车辆画出虚假长条。两项均先复现失败，再修复并通过；Albertville真实雷达额外24个图外点的边缘复核见 [border_regression.json](runs/learned_cross_scene_validation/border_regression.json)。公共传感器和原始观测未改动。

最终Python3.8/PyTorch1.9与Python3.13/PyTorch2.9各181项全部通过（含真实视频），修复后四张真实地图重新运行，200步指标与上表一致。原Maze数值oracle再次核验，网络logits、旧输入裁剪、目标解码最大误差均为0，见 [legacy_python38.json](runs/learned_cross_scene_validation/legacy_python38.json)。现有后台Random评测不重启，旧批次源码来源以其启动时metadata/manifest为准。

## 31. Indoor/Outdoor 参数对齐及学习策略可选 A*（2026-10-19）

按用户要求修改同两份学习策略配置，不增加重复启动文件：[Indoor](configs/vit_crossatt_indoor_Hometown.yaml)、[Outdoor](configs/vit_crossatt_outdoor_Boston_2_map.yaml)。场景基本参数分别来自原 `yaml/indoor.yaml`、`yaml/outdoor.yaml`，Random权重继续用于跨场景推理，并在日志标明训练/运行场景；原algo/is_train属于训练设置，不作为本次推理算法。逐项核对22个映射字段/场景，记录在 [parameter_alignment.json](runs/learned_scene_alignment/parameter_alignment.json)。

| 设置 | Indoor | Outdoor |
| --- | --- | --- |
| 地图原生分辨率 | 0.1m | 1.5m |
| 物理步上限 | 15×40=600 | 20×40=800 |
| 最大速度 / DWA限速 | 0.6m/s | 6m/s |
| 雷达 / 感知 | 1m / legacy | 20m / legacy |
| 通信距离 | 80m | 80m |
| 碰撞阈值 / DWA影响距离 | 0.06m / 0.252m | 0.75m / 3.15m |
| 模型决策间隔 / 推理设备 | 40步 / CUDA | 40步 / CUDA |
| DWA采样 / 预测 / 障碍权重 | 3×21 / 5步 / 100 | 3×21 / 5步 / 100 |
| A* / 未知区域 / 重规划间隔 | 开启 / 允许 / 40步 | 开启 / 允许 / 40步 |
| A* lookahead | 0.5m | 5m |

保留用户明确指定的5步DWA预测；原场景YAML没有该字段。原DWA障碍权重100和最大转角π/3来自旧实现默认值。原实现的终点/对数评分与当前平台的轨迹安全检查/线性评分仍有区别；“参数对齐”不代表两套仿真数值完全相同。

复用现有 `global_planners/astar.py` 与runner失败反馈循环。学习策略输出逆投影后的世界坐标目标；A*另按真实地图bounds/resolution建立逐车独立观测历史，与125²模型网格分开。仅传已知边界和分辨率，不读取真实障碍物或空闲图。DWA目标容差按原生导航格分辨率收紧，地图元数据增加 `navigation_grid`，批量模式仍集中到 `metadata.maps[map]`，不改变结果目录布局。

`policies/learned/vit_crossatt.py`新增导航反馈：`goal_blocked/no_path/goal_outside_map`使本轮相应区域禁选，从同一次推理的允许区域中按logit顺序换选；连续偏移与参考车辆位置均保持该次模型输入的值。复用runner每观测最多4次额外重试，其他车辆目标不变；候选耗尽停车，下一次定期模型推理重新评估。`start_blocked`不作为目标失败；反馈按episode/step/revision过滤过期信息。关闭A*时保持原推理/目标行为。

A*越界目标返回独立失败状态并清空该车旧路线，不直线降级驾驶。模型适配与A*共用历史副本的世界边界过滤，图外传感器舍入带不写入历史，已碰撞图外车辆不使其他车辆终止。独立审查发现负原点地图的float32减法可将已夹到上边界内的点再次舍入到图外，已先复现并修复：仅历史副本及导航坐标计算使用float64，原始观测和真实物理状态不改变。原传统算法A*回归通过。

修复后短程验证使用CPU推理覆盖两场景各两图，每图120物理步，图片每40步保存；正式启动YAML仍为CUDA、每5步一帧。四图全部完成、三车均无碰撞，记录中的A*均有有效路径；模型更新发生在0/40/80步，终止步不再推理：

| 场景 / 地图 | 120步覆盖率 |
| --- | --- |
| Indoor / Hometown | 68.42% |
| Indoor / Hainesburg | 27.03% |
| Outdoor / Boston_2 | 14.10% |
| Outdoor / Austin_0 | 10.89% |

详见 [验证报告](runs/learned_astar_validation/verification.json)、[验证脚本](runs/learned_astar_validation/validate_scenes.py)、[运行日志](runs/learned_astar_validation/runtime.log)。短程结果用于证明坐标/路径/调度兼容，不作为探索质量排名或全量评测结论。Python3.13/PyTorch2.9、Python3.8/PyTorch1.9各187项完整测试通过（含真实FFmpeg/ffprobe）；六项新增学习A*测试涵盖换选不重复、推理次数不增加、旧参考位置保持、过期反馈、越界目标及负原点边缘。未新挂全量Indoor/Outdoor实验。

## 32. TaskExp 预训练、共享 policy 架构与四来源数据（2026-10-29）

本阶段完成离线三任务预训练和policy共用模型；尚未加入VDA2C等强化学习更新循环。统一命令仍为 `python -m maexp --config ...`，新增 `experiment.mode: pretrain`。仿真/评测/采集继续使用原runner，训练由独立优化循环处理，不把optimizer或GT带入仿真环境。

```text
collection batch roots (one or many, old/new schema2 layout)
  → data/taskexp.py: individual histories, map-group split, replay deduplication
  → shared ViTCrossAttPreprocessor: per-map fit125 → rear-axle crop → image128
  → models/taskexp.py: existing ViTCrossAttModel actor + map decoder
  → pretrain/taskexp.py: AdamW / AMP / accumulation / DDP / validation
  → last.pt (resume), actor.pt / best_actor.pt (policy inference)
  → existing vit_crossatt policy → optional A* → DWA → simulation/evaluation
```

主要文件与职责：

- `data/taskexp.py`：读取多个collection批次，每条记录保留独立车辆几何及地图bounds/resolution；不修改原采集文件。仅接受schema2的自身探索历史。GT作为监督单独加载，未保存的原始点云不尝试恢复。
- `models/vit_crossatt.py`：提取可复用encoder/action head，原actor参数键和推理行为保留；训练实例与缓存冻结的推理实例分开。`models/taskexp.py`复用actor，增加8层地图decoder、区域分类/位置回归/地图重建损失。区域内point损失默认权重0，与原TaskExp实际求和一致，可在YAML开启。
- `policies/preprocessors/vit_crossatt.py`：在线/离线共用地图缩放、车辆位置绘制、后轴居中、插值与归一化。四来源训练设置fit_map=true；不同地图先按已知尺寸缩放125²。GT静态通道只监督free及boundary，未知/实心障碍内部不当作已知空闲；车辆位置通道包含所有当前车辆。
- `models/checkpoint.py`：支持原RLlib、TaskExp model字典和原生tensor checkpoint，严格检查actor键/形状；原生文件带输入几何契约、训练来源和mask阈值。评测场景不必匹配训练场景，但fit_map必须匹配输入契约。
- `pretrain/{config.py,taskexp.py}`：训练配置独立校验；全局有效agent数归一化，正确处理各rank标签数不同和尾部累积窗口；验证不补齐重复样本。last.pt保存optimizer/scaler、模型、epoch、每rank RNG、数据指纹与配置契约。学习率按epoch进度重建，恢复要求数据/训练参数/world_size不变。
- [8卡主脚本](src/maexp/pretrain/launch_8gpu.sh)、[四来源YAML](configs/pretrain_taskexp_four_sources.yaml)、[完整使用说明](src/maexp/pretrain/README.md)。脚本默认8进程；不足8卡明确报错，可用NPROC_PER_NODE调整。

最新用户要求允许**训练端混合四来源**，覆盖此前只用单来源训练的范围；采集端仍按单来源YAML运行，场景参数无需混合。新增Voronoi采集Maze、Random3、Outdoor各5图×2回合，seed104起，每回合最多1000步（达到终止条件可提前结束），不输出视频；Outdoor沿用A*。30回合均成功完成，保存在 [pretrain_four_sources](runs/pretrain_four_sources/)。联合已有两个Indoor批次，去掉50个重放副本后：

| 来源 | 唯一样本 | 训练 | 验证 |
| --- | ---: | ---: | ---: |
| Indoor | 171 | 126 | 45 |
| Maze | 497 | 397 | 100 |
| Random3 | 500 | 400 | 100 |
| Outdoor | 500 | 400 | 100 |
| 合计 | 1668 | 1323 | 345 |

按每个场景的地图分组留出20%，同地图不同回合不会跨split；重复轨迹由地图hash、seed、初始状态、step识别，冲突副本直接报错。逐样本均匀训练，未额外均衡场景。分辨率必须与保存GT网格一致，几何元数据进入恢复指纹。

首轮配置20epoch，AdamW betas(.9,.95)、weight_decay .05、warmup2、base_lr .0004；每卡batch8（每条含3车），8卡有效batch64。当前宿主机实测只有1张L20，因此实际运行 [单卡配置](runs/pretrain_four_sources/train_1gpu.yaml) 使用8次梯度累积，有效batch同为64、lr=.0001；实际训练日志在 [training.log](runs/pretrain_four_sources/training.log)。8进程CPU DDP已运行，与单进程等效batch的loss/有效标签数/Adam一阶矩对照通过；attention key bias的理论零梯度会受float32归约舍入和Adam epsilon放大，未宣称逐参数位相同，也未宣称实测8GPU。断点恢复与同设备连续训练权重逐元素一致。

独立审查发现并经RED→GREEN修复：恢复指纹遗漏实际使用分辨率、torch2.0–2.3具有weights_only但缺safe_globals导致加载失败；新增回归分别覆盖。详细测试/分布式报告在 [pretrain_validation](runs/pretrain_validation/)。此轮只证明训练与policy接入可运行，不将小数据20轮实验当作探索性能提升结论。

最终回归：Python3.13/PyTorch2.9、Python3.8/PyTorch1.9各197项全部通过（包含FFmpeg测试）；原Maze旧权重数值oracle误差为0。原TaskExp model+Namespace导入、未知参数拒绝、独立actor导出、同设备断点恢复均有测试。验证日志和报告保留在上述pretrain_validation目录。

首轮联合训练已结束：20轮、420次optimizer更新；最佳验证轮次9，三任务加权验证loss 2.244594。完整结果见 [result.json](runs/pretrain_four_sources/result.json)，可评测权重为 [best_actor.pt](runs/pretrain_four_sources/training_1gpu/best_actor.pt)，可恢复训练文件为 [last.pt](runs/pretrain_four_sources/training_1gpu/last.pt)。

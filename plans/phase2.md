# P2：点云边界、policy preprocessor、Voronoi 与 DWA 实施计划

**Goal:** 一个 YAML 在真实 Maze 上通过点云观测启动 Voronoi + DWA，并保留逐步全局图片及决策日志。

**Architecture:** 平台返回瞬时世界坐标点云包。policy 内的 preprocessor 累积和融合点云并栅格化，Voronoi 输出目标；DWA 根据同一量测边界和车辆运动模型输出控制。renderer 使用独立的场景快照及执行目标。

**Tech Stack:** 继续使用 Python >=3.8、NumPy、PyYAML、Matplotlib 和 unittest，不增加训练依赖。

**Spec:** ../platform.md 第 3.1 节和 P2 路线图。

## 约束与范围

- 所有写入限于 `platform_next/`；旧 MAexp/TaskExp、地图和既有环境不修改。
- 当前量测与累计算法状态分开，policy 不接收地图真值或 SceneSnapshot。
- 点格式 `(N,3)`、frame=`world`，二维 Maze 的 z 为 0；空点云合法。
- 保留 P1 运动与奖励；算法侧新表示在 policy 内形成。
- 先实现点云到栅格，不创建未使用的 image/node/graph 模块。
- Voronoi 保留按最短路径分区和前沿效用选择的思路。明确处理旧实现中的错误距离索引、等距分区、不可达目标及随机 fallback；新结果不声明与旧 bug 逐位一致。
- DWA 检查预测轨迹的障碍间距，复用车辆积分；全不安全时给出制动控制。

## 重点验证

1. 瞬时观测不会返回平台累积图或全局真值；量测数组与环境状态隔离。
2. preprocessor 记忆随 reset 清除，断连后新观测不跨组传播。
3. 无前沿、无人可达、已碰撞和等距目标分配都有有限、可解释输出。
4. DWA 的预测、控制约束、墙前避障与制动符合车辆模型。
5. P1 固定控制轨迹与奖励保持，P2 开关渲染不影响决策、状态或奖励。

## Task 1：瞬时点云观测

文件：`core/observations.py`、`agents/sensors.py`、`envs/exploration.py`、`tests/test_observations.py`。

接口：`PointCloudObservation`；batch 为 `{agents, communication_mask, step, timestamp, episode}`。每个 frame 包含自身 state/origin、free_points、obstacle_points、dynamic_points、collided 和 frame。

- [x] 写瞬时/累计区分、空云、坐标/时间及数据隔离的失败测试。
- [x] 实现当前量测包，保留内部统计；通过新测试及原 26 项测试。

## Task 2：policy 内的点云栅格化与 Voronoi

文件：`policies/preprocessors/pointcloud_grid.py`、`policies/base.py`、`policies/planning/frontier.py`、`policies/planning/voronoi.py`、相关 tests。

接口：`PointCloudGridPreprocessor.reset/process`；`PolicyDecision(kind, values, valid, revision, diagnostics)`；`VoronoiPolicy.reset/act`。

- [x] 写栅格坐标、跨步累积、重置、通信融合及动态点不写入静态图的失败测试。
- [x] 实现 per-agent 栅格记忆和通信组融合，保留算法独立参数。
- [x] 写已知可达前沿分区、两智能体分配、无前沿和重规划时序的失败测试，再实现 Voronoi。

## Task 3：独立 DWA 与共享运动公式

文件：`agents/vehicle.py`、`local_planners/dwa.py`、相关 tests。

接口：`integrate_state(state, control, dt, spec)`；`DWAPlanner.reset/plan(batch, decision)`。

- [x] 写预测与实际积分一致、控制范围、沿预测路径避障和无安全候选制动的失败测试。
- [x] 复用原公式，DWA 仅使用公开的量测、目标与运动约束。
- [x] 通过原运动对照与新 planner 测试。

## Task 4：配置、runner、图像与真实运行

文件：`core/config.py`、`policies/factory.py`、`runners/simulation.py`、`visualization/global_map.py`、`configs/voronoi_maze.yaml`、README/platform.md。

- [x] 写策略/planner 组合校验、单 YAML 端到端运行、目标记录和可视化一致性的失败测试。
- [x] 接入 factory、policy reset、goal/control 分派和逐步决策日志。
- [x] 在真实 map70 自主运行并检查目标、轨迹、探索率和碰撞；验证 P1 固定控制保留。
- [x] 全套测试在 Python 3.13/3.8 通过；完成一次独立审查、范围核对和进度更新。

## 执行记录

按用户本轮“开始实现”继续当前会话直接实现，先固定观测与预处理边界。保持现有目录隔离，不创建额外 worktree、不修改 git 状态。任务按测试失败→实现→验证的顺序推进。

- Task 1：4 项观测测试通过；连同 P1 共 30 项。量测数组复制并只读，计分掩码仍为环境内部状态。
- Task 2：6 项 preprocessor 和 5 项 Voronoi 测试分别 RED→GREEN。连通组持久化融合；Voronoi 只在已知可通行路径可达的前沿中选择目标。
- Task 3：6 项 DWA 测试 RED→GREEN。运动函数按原标量计算提取；预测轨迹逐步与实体推进一致。静态缓存归 planner，动态点只用于当前调用；无有效目标及无安全候选均制动。
- Task 3 补充：固定全范围加速度样本被预测时域速度约束过早排除，导致速度停在 0.6 m/s。新增动态窗口回归测试 RED→GREEN；按预测时域收窄采样边界，同时保留零加速度和制动。DWA 共 7 项测试。
- Task 4：5 项启动/组合/日志/渲染一致性测试 RED→GREEN。全套 53 项测试在 Python 3.13 通过。真实 map70 审查前运行 `runs/maze_voronoi/run_20261014T023945Z_a4489c62`，300 步 / 301 张图，覆盖率 13.74%→55.84%，无碰撞。已检查 0/150/300 的坐标、目标、轨迹和结束标记。
- P1 保留检查：重新运行固定控制 60 步，新运行 `runs/maze_visualization/run_20261014T023946Z_aa52a12f` 的 61 条记录与 P1 历史运行逐项比较，所有原有字段完全一致；新增字段仅记录决策与 planner。
- Final review：独立 reviewer 再次执行 53 项测试并复现两处边界问题；未发现 GT 泄露或运动/记录时序错误。
- Final: fixed 短预测时域评分退化 — `test_short_prediction_horizon_is_rejected` 及 YAML 参数测试 RED→GREEN；配置和 planner 都要求至少 3 个预测步。
- Final: important (regraded) 通信重连重复目标会削弱联合探索，长周期会放大影响；同一修复轮处理。
- Final: fixed 重连时重复锁定目标 — `test_reconnection_reallocates_duplicate_locked_goals_immediately` RED→GREEN，保留一个原目标并立即为其他智能体重新分配。
- Final: fixed 超速初始状态继续匀速 — `test_overspeed_start_recovers_toward_the_planner_limit` RED→GREEN，只选择减速的安全候选。
- 独立 reviewer 未重复的真实运行、图片检查、双 Python 版本、旧资源校验及 P1 日志对照由主 agent 完成；完整旧 episode/GPU/采集/训练兼容性仍为后续阶段，不纳入本阶段完成声明。
- Final verification：本轮修复后完整 56 项 unittest 在 Python 3.13 和原环境 Python 3.8 均通过，无待处理的审查问题。
- Final run：`runs/maze_voronoi/run_20261014T025842Z_e0d63eb4`，300 步 / 301 张图，55.84% 覆盖率，无碰撞；与审查前默认运行逐行日志完全一致，已检查的 0/150/300 图哈希一致。
- Final scope：74 份旧源码/配置/文档、11 份隐藏配置和 3 份地图校验不变；最终运行 27 份新源码校验与文件一致，原 YAML 一致，301 张图编号连续。仅写入新目录与测试临时目录，旧实现和环境未修改。

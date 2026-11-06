# P1：YAML、最小仿真与逐步可视化实施计划

**Goal:** 一份 YAML 在真实 Maze 地图上启动可复现的最小仿真，初始化和每个物理步生成可检查的全局图。

**Architecture:** 环境负责交互和时序，vehicle 负责运动与几何，sensor 负责感知，policy 提供控制输入。renderer 只消费快照；runner 负责配置、日志及图片保存。当前使用固定控制策略验证基础模块，后续 P2 接入 Voronoi 与 DWA。

**Tech Stack:** Python >=3.8、NumPy、PyYAML、Matplotlib；标准库 unittest。使用新目录中的独立虚拟环境验证，不修改已有 maexp 环境。

**Spec:** ../platform.md，第 3、4.1、4.2、7 节。

## 全局约束

- 所有新增文件位于 `platform_next/`；原 MAexp、TaskExp 和既有虚拟环境保持原样。
- 原地图只读引用 `../../map/maze/map70_*`，路径相对 YAML 解析。
- `simulate` 模式用于本阶段直接控制调试；collect/pretrain/train_rl/evaluate 待各阶段实现，未实现的模式明确报错。
- 保留原后轴状态 `[x,y,v,theta]`、中心偏移 `length/2`、运动公式与 `.989` 的遮挡余弦阈值。默认 wheelbase 与原 `agent_wide` 相同。
- 新实现使用 NumPy 的 CPU 路径；GPU 和旧训练数据图像格式不属于 P1。
- 物理 step 后生成一致快照。初始探索率显示实际初始感知结果，终止帧在重置前保存。

## 关注的输入与失败条件

- 拼错字段、重复 key、非法数值及缺失地图在创建运行输出前失败。
- 从不同工作目录启动时，资源路径和输出路径保持正确。
- 初始状态无效、动作缺失或越界不能使环境部分更新。
- 无显示服务时输出 PNG；不同运行及 episode 不互相覆盖。
- 关闭可视化后，同一 seed 与动作序列得到相同状态、奖励和探索率。

## Task 1：配置与包入口

文件：`pyproject.toml`、`src/maexp/__init__.py`、`core/config.py`、`tests/test_config.py`。

接口：`load_config(path) -> dict`，返回补齐默认值且解析资源路径后的配置；`ConfigError` 说明字段路径。

- [x] 先写配置路径、重复 key、未知字段、非有限数值及当前模式的失败测试，运行确认缺少功能。
- [x] 实现安全 YAML 加载、嵌套默认值、验证及相对路径解析；运行配置测试。

## Task 2：场景快照与全局 renderer

文件：`core/types.py`、`visualization/global_map.py`、`tests/test_visualization.py`。

接口：`SceneSnapshot` 描述同一时刻的地图、感知、位置、轨迹、碰撞与指标；`GlobalRenderer.render(snapshot, path)` 保存 PNG。

- [x] 先写无显示服务保存 PNG、矩形地图坐标和渲染不修改快照的测试，运行确认失败。
- [x] 实现 renderer，固定坐标、图例、智能体颜色、朝向和轨迹；检查测试生成图。

## Task 3：地图、智能体、感知和环境步进

文件：`envs/maps.py`、`agents/vehicle.py`、`agents/sensors.py`、`envs/exploration.py`、对应 tests。

接口：`PointCloudMap.load(root, scene, name, resolution)`；`Vehicle.advance(control, dt)`；`PointCloudLidar.observe(...)`；`ExplorationEnv.reset()/step(controls)/snapshot()`。

- [x] 先写手算运动、原公式对照、墙后遮挡、几何碰撞、终止/失效冻结和非法动作原子失败的测试，运行确认失败。
- [x] 分模块实现，运动与感知对照原源码；统一完成运动、碰撞、感知、奖励、计数后生成快照。
- [x] 在真实 map70 上核对点云载入与初始化，不复制地图。

## Task 4：YAML 到运行产物的完整流程

文件：`policies/scripted.py`、`runners/simulation.py`、`__main__.py`、`configs/visualize_maze.yaml`、`README.md`、`tests/test_runner.py`。

接口：`ScriptedPolicy.act(observation) -> controls`；`run_simulation(config) -> run_dir`；`python -m maexp --config FILE`。

- [x] 先写命令行完整运行、N+1 图像、终止帧、两次运行独立目录及开关可视化状态一致的测试，运行确认失败。
- [x] 实现 runner、原配置/解析配置/版本记录及逐步 JSONL；在真实地图运行 60 个物理步。
- [x] 检查初始化、中间和最后一张图；完成完整 unittest、包安装及 Python 3.8 的兼容检查。
- [x] 复核改动范围，更新 platform.md 中的实现边界、验证证据和下一阶段事项。

## 执行记录

用户已要求开始第一阶段，采用当前会话直接实现。按已约定目录隔离，不创建额外 worktree；`.git` 为只读，不进行提交。每项任务记录首次失败和通过结果，阶段结束做一次独立审查。


执行结果：四项任务均完成。首次配置/renderer/仿真/runner 测试因对应功能缺失而失败，再经实现通过。独立审查的两项初始化问题有失败回归记录并已修正。最终 26 项测试在 Python 3.13 与 Python 3.8 通过；map70 60 步保存 61 张图。原文件、地图与环境配置的校验通过，详情见 platform.md 第 9、10 节。

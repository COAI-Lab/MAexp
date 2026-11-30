# 配置入口

从 `platform_next/` 执行命令。YAML 中的资源路径相对于 YAML 文件所在目录解析；内嵌场景配置也遵循这一规则。先加 `--check` 检查配置，再去掉它运行。

| 任务 | 配置 | 推荐入口 |
| --- | --- | --- |
| 采集 | `collection/<scene>.yaml` | `bash scripts/collect.sh --config CONFIG --check` |
| 固定测试集评测 | `evaluation/<scene>/<policy>.yaml` | `bash scripts/evaluate.sh --config CONFIG --check` |
| 全量预训练，单节点 8 卡 / 双节点 16 卡 | `pretrain/taskexp.yaml` | `scripts/pretrain_single.sh` / `scripts/pretrain_multi.sh`，先加 `--check` |
| Maze RL，两卡 | `rl/vda2c_maze.yaml` | `bash scripts/rl_single.sh --check` |
| Mixed RL，十六卡 | `rl/vda2c_mixed.yaml` | `bash scripts/rl_multi.sh --check` |

`--check` 只校验配置与资源引用，不启动仿真、数据索引、Ray 或训练；真实 GPU 数量、运行库和节点连通性在正式启动时检查。地图、测试集、权重和预训练数据需要按本机实际情况准备。

## 预训练：一个模板，两种启动规模

仅保留 `pretrain/taskexp.yaml`。单节点入口默认 1×8 GPU，多节点入口默认 2×8 GPU；两者读取同一 YAML，数据地址和训练参数相同。节点数由 single/multi 启动脚本控制，默认每节点 8 个进程。

数据是 `runs/data_snapshots/all_scenes_76686_20261109/` 下的六个 `collect_*` 快照：Maze 三批、Random 一批、Room 一批、Dungeon 一批，共 76,686 个达标 episode、2,373,446 份样本。快照通过链接引用原始采集文件，应保留原始数据。

每卡参数沿用原全量预设：`batch_size=512`、`accumulation_steps=1`、`workers=32`、`learning_rate=0.004`。有效全局 batch 分别为 4096/8192。

`experiment.output_dir` 是新运行的命名前缀。模板启用 `experiment.unique_run: true`，正式训练时 rank 0 按节点/进程规模、UTC 时间和随机编号选择目录并同步给所有进程，例如 `runs/taskexp_1n8g_<时间>_<编号>/` 或 `runs/taskexp_2n16g_<时间>_<编号>/`。目录中保存实际 `config.resolved.yaml`；`--check` 不生成目录。恢复训练时填入实际输出目录与 `pretrain.resume`，恢复路径不自动重命名。未启用 `unique_run` 的旧配置保持原来的固定输出行为。

## RL：只保留两个文件

`rl/` 无子目录，也无单独的环境 YAML；场景环境参数写在每个 `environment_config` 条目的 `config` 映射中。

| 预设 | 场景 | Learner | 采样 | 决策间隔 | batch_episode |
| --- | --- | --- | --- | --- | --- |
| `vda2c_maze.yaml` | maze | 1 GPU | 4 workers × 0.25 GPU，共用另一张卡 | 15 个物理步 | 2 |
| `vda2c_mixed.yaml` | maze/random/room/dungeon | 一节点 8 GPU | 另一节点 8 workers × 1 GPU | 15 个物理步 | 8 |

Mixed 每个 episode 以相同概率选择四类场景，再在对应训练地图中抽样；单次 batch 的场景数不保证严格等分。环境物理时限、车辆、传感器、奖励、DWA/A* 参数均保留原预设。Mixed 的十六卡设置来自整理前的 `vda2c_mixed_16gpu.yaml`。

内嵌场景仍经统一配置校验，支持相对地图路径。旧实验使用的外部环境 YAML 引用方式继续可加载。启动时生成的运行副本会展开资源绝对路径，保存在 `runs/configs/`；后续修改模板不会改动旧实验记录。

## 评测

每个场景、每种方法保留一份正式配置，全部使用固定测试集，默认不保存图片和视频。修改 `policy.model.checkpoint` 切换学习权重，修改 `evaluation.start_index/max_episodes` 选择短测窗口。

| 场景 | 样例数 | 地图数 | 学习策略配置 |
| --- | --- | --- | --- |
| indoor | 2000 | 72 | `evaluation/indoor/vit_crossatt.yaml` |
| outdoor | 500 | 34 | `evaluation/outdoor/vit_crossatt.yaml` |

传统策略的工作栅格覆盖对应固定全集的全部地图及原生 ray-cell 返回范围，并保留边界余量；学习策略继续使用 `fit_map` 的逐地图画布。

Indoor 学习策略使用已验证的 DWA `prediction_steps=3, obstacle_weight=10, multi_para=4`，决策间隔 20，最大 1000 步，无 A*。Outdoor 使用 DWA `3/100/3.5`，决策间隔 150，最大 5000 步，A* 前视 15 m、膨胀半径 2.3 m，并启用无进展反馈及 1 m/s、15 m 的低速脱困。这些是有恢复机制的评测设置；学习策略默认权重为 mixed `checkpoint_010200`。

成功判定为团队覆盖率严格超过 95%，碰撞按 episode 另行统计，不包含在该成功条件中。各方法的策略及规划参数独立配置；修改后应保留实际运行配置。

## 采集和历史预设

采集目录平铺，仅保留四份配置：`maze.yaml` 用 Voronoi，目标 5000 个达标回合；`random.yaml`、`room.yaml` 用 RRT，`dungeon.yaml` 用 APF，目标均为 15000 个达标回合。需要调整规模时修改对应文件的 `collection.target_saved_episodes`，无需增加同场景模板。入口默认使用 `maze.yaml`，后台兼容入口也使用同一配置。

精简前的其他采集预设原样保存在 `runs/maintenance/collection_flatten_20261129/retired_configs/`，全部原件和解析前后等价记录位于该维护目录。保留的四份配置只调整相对路径，解析后的参数和输出位置与所选原预设一致。

旧的四来源预训练和旧全量 Maze 快照配置所需数据已不存在，已原样移至 `runs/maintenance/config_organization_20261129/retired_configs/pretrain/`；没有替换成其他数据集。整理前的文件及配置等价检查保存在同一维护目录。历史 RL 预设的原件也保存在该目录的 `before/configs/rl/`。

# 测试集

用于多智能体探索策略的固定初态评测。`seen` 用于评估训练地图上的表现，`unseen` 用于评估未见地图上的泛化能力。

地图目录现按 `map/<类型>/seen|unseen` 组织。Random 的现有 seen 地图实际为 map0–70 排除已缺失的 map24，共70张；`random_seen.npz` 的原始名单仍为 map0–69，其中6个回合引用缺失 map24。此次目录整理保留测试集原数据并记录该缺件，没有用其他地图替代；详见 [地图整理说明](../map/support/README.md)。

| 文件 | 场景 | 地图范围 | 回合数 |
| --- | --- | --- | ---: |
| `maze_seen.npz` | Maze 迷宫 | 训练地图 map0–69 | 1000 |
| `maze_unseen.npz` | Maze 迷宫 | 测试地图 map70–79 | 1000 |
| `random_seen.npz` | Random 随机地图 | 训练地图 map0–69 | 1000 |
| `random_unseen.npz` | Random 随机地图 | 测试地图 map71–80 | 1000 |
| `room_unseen.npz` | Room 房间 | test 分区 map1500–1999，共 500 张，每张 4 回合 | 2000 |
| `dungeon_unseen.npz` | Dungeon 地牢 | test 分区中固定选取的 2000 张地图，每张 1 回合 | 2000 |
| `indoor_unseen.npz` | Indoor 室内 | unseen 全部 72 张地图，每张 27–28 回合 | 2000 |
| `outdoor_unseen.npz` | Outdoor 室外 | unseen 全部 34 张地图，每张 14–15 回合 | 500 |

所有文件均为 NumPy `.npz` 格式，每回合包含 3 台机器人的固定初始状态和对应地图。比较不同策略时，应使用同一测试集和环境设置。

## Indoor / Outdoor 固定初态

2026-11-28 新建，均覆盖当前类型的全部地图，未限制为历史评测的四张 Outdoor 地图。
Indoor 的 56 张地图各 28 回合、16 张各 27 回合；Outdoor 的 24 张地图各 15 回合、
10 张各 14 回合。以 seed 4 确定额外回合的地图、回合顺序和各回合的独立采样种子。

复用 `ExplorationEnv._initial_states`：从可通行点随机选择三车位置，初速为 0，
朝向在 `[-pi, pi]` 均匀采样。车辆和环境参数来自各场景现有的
`configs/evaluation/<场景>/voronoi.yaml`，保留 Indoor 0.1 m、Outdoor 1.5 m 的地图分辨率。
采用原生初始碰撞检查（阈值为正常碰撞阈值的三倍：Indoor 0.18 m、Outdoor 3.3 m）。
全部 2500 个回合均校验可通行点、种子重放、原生 reset、初始感知和零起始碰撞。

NPZ 与既有文件格式相同，包含 `text_set: float32 (回合数, 3, 4)`、
`test_id: int64 (回合数,)` 和有序 `map_names`；状态列为 `[x, y, velocity, theta]`。
生成器会额外写出同名 JSON，保存地图顺序、每张地图回合数、每回合种子、环境/车辆参数、源地图和 NPZ 的 SHA-256，以及验证结果。当前工作区已按清理要求删除两个 JSON；现有 NPZ 中仍包含评测所需的地图顺序和初始状态。

生成器仅保留在本地，不随本次发布上传。以下命令供拥有该脚本的本地工作区使用；生成器拒绝覆盖现有 NPZ，`--verify-only` 还要求保留对应 JSON，因此当前已删除 JSON 的两份测试集不能直接运行该复查命令：

```bash
.venv/bin/python testset/generate_indoor_outdoor.py
.venv/bin/python testset/generate_indoor_outdoor.py --verify-only
```

使用新测试集评测时，在所选 YAML 中将 `experiment.mode` 设为 `evaluate`，
`evaluation.testset` 指向对应 NPZ，`evaluation.map_names` 使用 NPZ 中的有序
`map_names`，并设 `environment.map_split: unseen`。完整评测使用
`evaluation.start_index: 0`、`evaluation.max_episodes: null`。
正式 Indoor/Outdoor YAML 已接入对应固定全集，默认关闭图片和视频。测试集生成器独立解析模板中的仿真参数，目标 NPZ 尚不存在时也可生成。


地图采用 `map/<类型>/seen|unseen` 布局。Random 当前 seen 目录为 map0–70 排除
已缺失的 map24；上表 random_seen 的 map_names 元数据仍是 map0–69，其中涉及
map24 的 6 个回合缺少地图原件。本次目录整理未替换地图或改写该测试集，详见
[地图缺件记录](../map/support/missing_assets.json)。

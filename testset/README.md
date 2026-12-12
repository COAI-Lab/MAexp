# 测试集

[English](README_en.md) | 简体中文

固定测试集为每个评测回合指定地图和机器人初始状态。`seen` 使用训练地图，`unseen` 用于评估未见地图上的表现。地图和 NPZ 数据需单独准备。

## 现有测试集

以下测试集均使用 3 个机器人。

| 文件 | 地图 | 回合数 |
| --- | --- | ---: |
| `maze_seen.npz` | map0–69 | 1000 |
| `maze_unseen.npz` | map70–79 | 1000 |
| `random_seen.npz` | map0–69，排除 map24，共 69 张 | 1000 |
| `random_unseen.npz` | map71–80 | 1000 |
| `room_unseen.npz` | 500 张，每张 4 回合 | 2000 |
| `dungeon_unseen.npz` | 2000 张，每张 1 回合 | 2000 |
| `indoor_unseen.npz` | 72 张，每张 27–28 回合 | 2000 |
| `outdoor_unseen.npz` | 34 张，每张 14–15 回合 | 500 |

## 生成与校验

完成[环境安装](../README.md#environment-setup)后，从仓库根目录运行 [生成器](generate_testset.py)。每张地图需要在 `map/<scene>/<seen|unseen>/` 下存放 `<map_name>_freespace.npy`、`<map_name>_obstacles.npy` 和 `<map_name>_boundary.npy`。

```bash
"$PYTHON" testset/generate_testset.py \
  --scene maze --map-names map70 map71 --episodes 100 \
  --output testset/maze_unseen_custom.npz
```

默认读取 `configs/evaluation/<scene>/voronoi.yaml`，使用配置分区内的全部完整地图。现有模板默认选 `unseen`。可用 `--config`、`--map-root`、`--map-split` 或 `--map-names` 覆盖。`--seed` 默认为 `4`，`--output` 默认为 `testset/<scene>_<split>.npz`。每张所选地图至少需要 1 个回合，回合数最多相差 1。相对命令行路径以当前目录为基准，YAML 内路径以 YAML 所在目录为基准。

生成器在 CPU 上采样并校验初始状态，机器人数量来自 `agents.count`。现有学习模型和 RL 接口要求 3 个机器人。校验通过后输出 NPZ 和同名 JSON，已有输出会保留。JSON 记录地图顺序、回合种子、参数、文件哈希和校验结果。保留 JSON 后可重复校验，记得沿用生成时的配置、地图根目录和分区覆盖选项。

```bash
"$PYTHON" testset/generate_testset.py \
  --scene maze --output testset/maze_unseen_custom.npz --verify-only
```

## 用于评测

NPZ 包含 `text_set`（`float32 (N, A, 4)`，每台机器人为 `[x, y, velocity, theta]`，朝向单位为弧度）、`test_id`（`int64 (N,)`，地图的零基下标）和有序字符串数组 `map_names`。评测直接读取 NPZ，JSON 用于生成器校验。

在 `configs/evaluation/maze/voronoi.yaml` 中保持 `experiment.mode: evaluate`，让 `environment.map_split` 与生成时一致。更新以下字段，地图顺序须与 NPZ 一致。将 `max_episodes` 设为 `null` 会运行从 `start_index` 开始的所有回合。

```yaml
evaluation:
  testset: ../../../testset/maze_unseen_custom.npz
  map_names: [map70, map71]
  start_index: 0
  max_episodes: null
```

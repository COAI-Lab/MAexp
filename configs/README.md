# 配置索引

从仓库根目录运行 [启动脚本](../scripts/README.md)。命令行传入的 YAML 路径相对于当前目录，YAML 内的资源路径相对于该文件所在目录。运行前按本机位置设置地图、测试集、权重和采集数据路径。

| 任务 | 配置 | 脚本 |
| --- | --- | --- |
| 数据采集 | `collection/<scene>.yaml` | `scripts/collect.sh` |
| 固定测试集评测 | `evaluation/<scene>/<policy>.yaml` | `scripts/evaluate.sh` |
| TaskExp 预训练 | [pretrain/taskexp.yaml](pretrain/taskexp.yaml) | `scripts/pretrain_single.sh` 或 `scripts/pretrain_multi.sh` |
| Maze 强化学习 | [rl/vda2c_maze.yaml](rl/vda2c_maze.yaml) | `scripts/rl_single.sh` |
| 四场景强化学习 | [rl/vda2c_mixed.yaml](rl/vda2c_mixed.yaml) | `scripts/rl_multi.sh` |

## 采集与评测

- 采集预设使用 Maze 的 Voronoi、Random 和 Room 的 RRT，以及 Dungeon 的 APF。通过 `collection.target_saved_episodes` 控制采集规模，Maze 为 5000，其余场景为 15000。
- 评测用 `policy.model.checkpoint` 设置学习策略权重，用 `evaluation.start_index` 和 `evaluation.max_episodes` 选择评测范围。固定数据要求见 [测试集说明](../testset/README.md)。
- Indoor 和 Outdoor 的学习策略各自使用 YAML 中的 DWA 和决策间隔。Outdoor 还启用了 A* 和低速脱困。成功条件为团队覆盖率严格大于 95%，碰撞单独统计。

## 训练

- 预训练的单机和多机启动复用同一个 YAML。修改 `data.roots` 选择采集批次，训练参数和断点恢复见 [TaskExp 说明](../src/maexp/pretrain/README.md)。
- RL 场景配置位于 `environment_config` 各条目的 `config` 中。Maze 使用 1 张 learner GPU 和 4 个各占 0.25 GPU 的采样 worker。四场景预设使用 8 张 learner GPU，另一节点运行 8 个各占 1 GPU 的采样 worker，每个回合等概率选择一个场景。

# TaskExp 预训练

TaskExp 复用评测策略的 ViT actor，监督目标区域分类、位置回归和地图重建。目标在区域内的偏移由 `pretrain.loss_weights.point` 控制，代码默认权重为 0，当前训练模板显式设为 1。

## 启动与配置

单机和多机使用同一份 [taskexp.yaml](../../../configs/pretrain/taskexp.yaml)。启动命令见 [单节点](launch_single_node.md) 和 [多节点](launch_multi_node.md)，默认分别使用 1×8 GPU 和 2×8 GPU。单卡示例从仓库根目录执行。

```bash
NPROC_PER_NODE=1 bash scripts/pretrain_single.sh --config configs/pretrain/taskexp.yaml
```

先设置 `PYTHON` 指向 PyTorch 环境，并配置可访问的 `data.roots` 和 `pretrain.index_cache`。模板引用 Maze、Random、Room、Dungeon 的六批采集快照，默认训练 4000 轮，预热 40 轮。每卡 batch 为 512，累积 1 次。有效全局 batch 为每卡 batch × 累积步数 × GPU 数，默认单机为 4096、双机为 8192。可按资源调整 batch 和进程数。

新训练启用 `experiment.unique_run` 时会创建独立目录，并保存 `config.resolved.yaml`。为避免覆盖，未启用独立目录时请为新训练填写空目录。

## 数据与索引

- `data.roots` 接收一个或多个 `collect_*` 目录，支持精简版和完整版 schema 2 独立观测样本。多场景训练启用 `data.fit_map: true`，每场景按地图划分训练集与验证集。重复样本会去重，同一轨迹和步数的数据内容冲突时会报错。
- 快照通过链接引用源数据。训练及索引校验期间，保持快照和源文件一致。多节点需要把数据、索引和输出挂载到相同路径。
- 单节点在启动训练进程前准备索引。多节点由全局 rank 0 校验或构建索引，其他 rank 等待并读取。日志中的 `index_ready` 表示索引就绪，`data_preflight_completed` 表示各 rank 已完成数据准备。
- 缓存默认放在训练目录同级的 `.pretrain_indexes/`，也可用 `pretrain.index_cache` 指定训练目录之外的路径。预构建可运行 `"$PYTHON" -m maexp.pretrain.index --config configs/pretrain/taskexp.yaml`。

## 权重与诊断

| 产物 | 用途 |
| --- | --- |
| `last.pt`、`checkpoint_epoch_*.pt` | 完整训练断点。每轮更新 `last.pt`，每 `pretrain.save_every_n_epochs` 轮保留额外断点，设为 0 可关闭额外保留。 |
| `actor.pt`、`best_actor.pt` | 最新和最佳 actor，可用于评测或初始化 RL。用 `policy.model.checkpoint` 选择权重，并使 `policy.preprocessor.fit_map` 与训练配置一致。 |
| `metrics.jsonl`、`summary.json`、`data_manifest.json` | 训练指标、进度、数据来源与划分。 |

续训时将 `pretrain.resume` 指向完整训练断点，并使用原目录、相同的模型与训练参数、数据和进程数。更换数据、进程数或训练设置时，用 `pretrain.init_checkpoint` 初始化 actor 并开始新训练。

模板已开启 `pretrain.diagnostics.enabled`。出现 NaN 或 Inf 时，在 `diagnostics/` 查阅各 rank 指标、故障 JSON 和诊断快照。AMP 梯度溢出会记录为 `amp_overflow`，训练沿用 GradScaler 的跳步和缩放行为。

## 快照与可视化

使用已发布的采集回合创建快照，将其中的 `collect_*` 子目录填入 `data.roots`。可视化使用含 decoder 的完整训练断点。

```bash
"$PYTHON" -m maexp.data.snapshot \
  --roots /path/to/collect_batch --output runs/data_snapshots/my_snapshot
MPLCONFIGDIR=/tmp/maexp-mpl "$PYTHON" -m maexp.visualization.pretrain \
  --roots runs/data_snapshots/my_snapshot/collect_batch \
  --checkpoint /path/to/last.pt --count 100 --seed 4 --output runs/pretrain_preview
```

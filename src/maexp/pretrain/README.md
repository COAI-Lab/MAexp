# TaskExp 预训练

统一入口：`python -m maexp --config CONFIG.yaml`，YAML 使用 `experiment.mode: pretrain`。
数据采集仍走原 batch runner；训练是独立优化循环，直接复用现有 ViT actor 和在线输入转换，不依赖 Ray、MARLlib、timm 或 TaskExp 运行环境。

启动说明：[单节点](launch_single_node.md)、[多节点](launch_multi_node.md)。推荐入口位于仓库 `scripts/`；`scripts/` 仅保留两个独立预训练启动脚本；旧 `launch_8gpu.sh` 按 NNODES 转发，默认双节点行为保持不变。

单节点和多节点共用一份 `configs/pretrain/taskexp.yaml`，默认分别为 1×8 GPU / 2×8 GPU。每卡 batch=512、累积=1，有效全局 batch 分别为 4096/8192。正式启动时自动生成包含拓扑与时间戳的独立目录，并保存实际配置；恢复训练使用显式的原运行目录。

## 单节点 8 卡启动

```bash
PYTHON=/path/to/pytorch/python bash platform_next/scripts/pretrain_single.sh \
  platform_next/configs/pretrain/taskexp.yaml
```

单节点入口固定单机，默认8个进程；可用 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` 选卡、`NPROC_PER_NODE` 改进程数。
从任意目录运行时传入配置绝对路径。CUDA设备不足会在启动前报错。
每卡 `batch_size` 是联合样本数（每条含3个agent），有效batch = batch_size × accumulation_steps × 卡数。
示例是8×1×8=64；单卡等效配置为batch_size=8、accumulation_steps=8。
`learning_rate: null` 时使用 base_learning_rate × 有效batch / 256；显式learning_rate优先。
默认20轮是首轮功能性预训练实验，不代表已收敛。可在开始前调整epochs、warmup_epochs等参数。

单节点启动先在单进程中构建/验证数据索引，完成后才运行 torchrun；多节点通过 torchrun 的统一会合启动，各 rank 在CPU rendezvous store中共享一次新的索引验证会话。仅全局 rank 0 扫描、构建和发布索引，其他 rank 等待发布完成后校验会话、文件状态及SHA256并只读加载，不依赖NAS跨节点文件锁；索引和验证记录的写入均使用独立临时文件。全部数据读取就绪后才初始化通信组，不通过 NCCL 广播完整数据集。预处理等待上限为24小时，独立于训练通信超时；torchrun会在任一进程失败时结束其余进程。日志中的 `index_inventory_progress`、`index_samples`、`index_ready`、`data_preflight_completed` 分别表示文件清单校验、样本指纹计算、单进程索引就绪、所有rank准备完成。

索引默认放在训练输出目录的同级 `.pretrain_indexes/`，可通过 `pretrain.index_cache` 指定文件（必须在训练输出目录之外）；`index_workers` 默认8，当前统一模板也使用8。索引复用前检查源码版本、配置、源文件清单/大小/修改时间及控制文件内容；缓存自身也校验SHA256。每次启动生成独立验证标识，供同次启动的rank共享验证结果。采集快照及其链接的原始文件在预处理和训练期间应保持不变。数据变化会重建索引，原来的数据指纹及断点一致性规则仍然适用。

`distributed_timeout_seconds` 默认1800秒；它不限制通信组创建之前的索引准备时间。这些索引/超时设置不改变训练语义，可在恢复旧断点时调整。单独预构建索引（不会启动训练）可运行：

```bash
PYTHONPATH=platform_next/src "$PYTHON" -m maexp.pretrain.index --config CONFIG.yaml
```

## 双节点 16 卡：全部 pretrain_data

配置为 `platform_next/configs/pretrain/taskexp.yaml`，包含 Maze、Random3、Dungeon、Room 六批数据的固定快照：76,686 个有效 episode、2,373,446 份 NPZ。中断的 Maze 批次只纳入已发布且含有效样本的回合。快照位于 `platform_next/runs/data_snapshots/all_scenes_76686_20261109/`，通过链接引用原始数据，两节点需以相同路径挂载这些目录。

每卡 batch 512、累积1次、16卡有效 batch 8192；每个训练 rank 使用32个 DataLoader worker。训练轮数仍为原全量 Maze 配置的4000轮，warmup40轮，四项 loss 权重均为1。

两节点均运行以下命令。将 `MASTER_ADDR` 替换为节点0的可达内网地址；节点0设置 `NODE_RANK=0`，节点1设置 `NODE_RANK=1`，两边 `MASTER_ADDR/MASTER_PORT` 一致：

```bash
set -euo pipefail
cd /mnt/shaohao_zhu_nas_Bzone/code/MAexp
export PYTHON=/mnt/data/cpfs/b5big/lerobot_navigation_data/GG-Nav/outputs/uv_env/pretrain_env/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/maexp-mpl
export NNODES=2 NPROC_PER_NODE=8 NODE_RANK=0  # 第二节点改为1
export MASTER_ADDR='<节点0内网IP>' MASTER_PORT=29500
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

"$PYTHON" -c 'import torch; print("Runtime:", torch.__version__, "CUDA:", torch.version.cuda, "GPUs:", torch.cuda.device_count(), flush=True)'
exec bash platform_next/scripts/pretrain_multi.sh \
  platform_next/configs/pretrain/taskexp.yaml
```

多节点由脚本传入 `--nnodes/--node_rank/--master_addr/--master_port`，不使用 `--standalone`。日志出现 `data_preflight_completed` 后，`pretrain_started` 应显示 `world_size: 16`、`effective_batch: 8192`。索引首次构建和所有 rank 读取完成前尚未进入训练。新输出目录类似 `platform_next/runs/taskexp_2n16g_<UTC时间>_<编号>/`，索引位于共享的 `platform_next/runs/.pretrain_indexes/all_scenes_76686_16gpu.json`。

PAI DLC 的 PyTorch 任务会在启动命令环境注入 `WORLD_SIZE`（节点数）、`RANK`（节点编号）、`MASTER_ADDR` 和 `MASTER_PORT`。对于两个8卡节点，在DLC选择节点数2、每节点8张H100，两个节点使用同一段启动命令：

```bash
set -eu
cd /mnt/shaohao_zhu_nas_Bzone/code/MAexp
export PYTHON=/mnt/data/cpfs/b5big/lerobot_navigation_data/GG-Nav/outputs/uv_env/pretrain_env/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/maexp-mpl
export NNODES="${WORLD_SIZE:?DLC must provide WORLD_SIZE}"
export NODE_RANK="${RANK:?DLC must provide RANK}"
export NPROC_PER_NODE=8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test "$NNODES" -eq 2
: "${MASTER_ADDR:?DLC must provide MASTER_ADDR}"
: "${MASTER_PORT:?DLC must provide MASTER_PORT}"
"$PYTHON" -c 'import torch; print("Runtime:", torch.__version__, "CUDA:", torch.version.cuda, "GPUs:", torch.cuda.device_count(), flush=True)'
exec bash platform_next/scripts/pretrain_multi.sh \
  platform_next/configs/pretrain/taskexp.yaml
```

这里不手动覆盖DLC的节点地址或编号。启动命令外层的 `WORLD_SIZE=2` 表示两节点，torchrun 启动后的训练进程环境会使用 `WORLD_SIZE=16`、`RANK=0..15`。变量定义见[PAI DLC内置环境变量](https://help.aliyun.com/en/pai/general-environment-variables)。

## 多批次、四来源

`data.roots` 是多个 `collect_*` 批次根目录列表，支持历史每回合data/samples及新版紧凑episodes格式。
只接受schema2独立观测历史（sharing:none），不把merge后的旧schema1冒充自身地图。
每个目录可以来自不同场景。多场景必须 `fit_map: true`：依各地图已知bounds缩放到125×125，随后按自身后轴位置平移、裁切与插值到128×128。
每条记录使用其采集配置内的车辆几何；不修改场景运行参数。原始数据保持世界坐标，不重写采集文件。

新采集的 step NPZ 只保存 schema_version、map_name、input、states、communication_mask、collided、goals、goal_valid、step、training_mask；GT/origin/resolution 从每图 GT.npz 回读。精简样本与历史完整 schema2 均可用于预训练，字段说明见[采集格式与操作参考](../../../docs/experiment-reference.md#单来源多地图数据采集)。reward/Return/next_state 等不参与 loss，回报与终点碰撞筛选已编码到 training_mask；三通道 input 格式保持不变。
数据指纹仍覆盖已保存字段，不改变旧数据的指纹和续训规则。同一轨迹/step的完整版和精简版会被判为冲突，不能同时混入；已有 checkpoint 续训继续使用原数据，替换数据则启动新训练。已有数据文件不会自动精简。

重复轨迹由地图源文件hash、初始状态、seed、step识别；内容完全相同只保留一次，同一轨迹/step内容冲突则报错。每场景单独按地图划分训练/验证，保证同一地图的重复采集不会跨集合。
例子中两个Indoor批次共有221文件，但50个是相同回合的重放，实际171个唯一样本。新增三类各10回合和它们一起读取。
所有来源按样本均匀抽样，未额外均衡场景；详细来源数量、去重和划分写入data_manifest.json。DDP训练末尾由DistributedSampler补齐少量样本；验证不补齐、不重复。

## 模型和标签

- 输入：每个agent自己的探索历史、其通信邻居当前车辆形状；邻居特征通过原cross attention交互。GT、未来状态、Return不进入actor。
- 三任务：探索目标所在区域分类、当前位置回归、完整地图重建。GT静态通道只监督free/boundary，未知及障碍物内部不当作free；车辆通道保留全体当前车辆。
- 默认region/state/map权重各1、point权重0，沿用原TaskExp实际loss求和。原程序计算point loss但默认未加入总loss；如希望同时学习区域内偏移，可显式设置point权重。
- 使用最终探索goal，非A* waypoint。training_mask过滤无效agent，仍保留其邻居上下文。不可选区域的分类标签排除并计数；超过局部125窗口的目标按旧实现裁剪并计数。
- 原始点云未保存，离线将已保存网格的格心投影到actor栅格；不能恢复原始点云的亚栅格细节。渲染、车辆几何、归一化与在线policy共用实现。
- 分布式loss按整个累积窗口、全部rank的有效agent数量归一化；不是各卡平均loss再直接平均。

## NaN／Inf 运行时诊断

可在 `pretrain` 下启用以下配置；全量16卡配置已开启。其他旧配置默认关闭，不改变原有训练契约。

```yaml
diagnostics:
  enabled: true
  log_every_n_steps: 50
```

每个批次检查输入、模型输出、各项loss、未缩放梯度，以及更新后的参数和Adam状态。训练时各rank在进入下一步反向传播前协调异常，诊断写盘完成后才共同退出；写盘失败也会打印错误并进入同一个退出同步点。验证集允许各rank批次数不同，统一在验证结束处协调退出，避免把单rank异常拖成其他rank的NCCL等待。

输出保存在训练目录的 `diagnostics/`：

- `rank_00000.jsonl` 等：每rank的学习率、未缩放梯度范数、AMP scale、各项loss局部sum/count；每50个优化器步及首步记录。epoch指标仍由原训练循环做全局规约。
- `failure_rank...json`：出错阶段、epoch/step/rank/主机、原始样本路径及地图、张量范围与NaN/Inf数量、loss分项和分母、AMP信息。
- 同名 `.pt`：诊断用模型、优化器、scaler和PyTorch/CUDA RNG状态，以及最多两条联合样本。输入／输出异常优先保存对应样本；其他阶段可能只保留代表样本，完整当前微批来源清单见JSON。它不是完整累积窗口的逐步回放。

只有AMP梯度溢出时，保留GradScaler原有的跳过更新／降低scale行为，记录 `amp_overflow`、异常梯度名称和统计。输入、前向、loss或参数状态异常则保存证据并结束训练。诊断会增加检查和跨rank同步，排查后可设 `enabled: false`；开启或关闭不影响旧checkpoint的resume契约。

历史DLC任务 `dlc1a3xdsb4nf6zq` 的日志与抽样checkpoint对比见 `runs/nan_investigation_dlc1a3xdsb4nf6zq/`。最后正常epoch为42；24个实际训练样本的FP32／AMP前向均有限，尚未复现原来的数值故障，不能仅凭旧日志认定学习率或AMP为根因。

## 输出与恢复

输出目录必须为空；恢复时设置 `pretrain.resume: /path/to/last.pt`。

- `last.pt`：完整模型/decoder、optimizer、AMP scaler、epoch/global_step、各rank RNG、配置契约和数据指纹。学习率由epoch进度确定，无独立有状态scheduler。
- 每轮训练及验证结束后更新 `last.pt`。`pretrain.save_every_n_epochs` 默认 `10`：另外保留 `checkpoint_epoch_0010.pt`、`checkpoint_epoch_0020.pt` 等完整训练断点，不自动删除历史文件；设为 `0` 关闭历史保留，仍每轮更新 `last.pt`。历史断点同样可用于 `resume`，从下一轮继续。此间隔可在恢复训练时修改，不影响旧断点兼容性。
- `actor.pt`：最新actor；`best_actor.pt`：按验证加权loss选出的actor（无验证时按训练loss）。均可直接作为 `policy.model.checkpoint`。
- `metrics.jsonl`、`summary.json`、`data_manifest.json`、`config.resolved.yaml`：指标、最近进度、来源与划分、配置。

`data_manifest.json` 保存来源、划分和数据指纹，并通过 `index_cache` 指向完整样本索引，避免在各卡等待期间重复写入数GB的展开JSON。索引内 `contexts` 保存共享地图/车辆元数据，`records` 每行为 `[path, context_id, trajectory, step, signature]`。

恢复要求模型/训练参数、数据、world_size不变；不能通过resume变更总epochs，因为会改变余弦调度。
更换数据/卡数或继续新一轮训练用 `init_checkpoint`，只初始化actor并重建optimizer/decoder。
支持已有RLlib checkpoint、原TaskExp `{'model': state_dict}`文件、原生actor/训练checkpoint。
不复用被缓存冻结的推理模型作为训练实例。Torch1.9的torch.load尚无weights_only，应只加载可信本地权重。

## 已完成数据快照与网络可视化

采集还在继续时，可以固定当前已发布且含有效样本的回合；不读取 `.workers` 或 `.pending`。在仓库根目录运行：

```bash
PYTHONPATH=platform_next/src "$PYTHON" -m maexp.data.snapshot \
  --roots pretrain_data/collect_<batch1> pretrain_data/collect_<batch2> \
  --output platform_next/runs/data_snapshots/<new_name>
```

快照保存独立元数据和回合清单，并链接原始已完成回合及地图；需保留源数据。训练配置的 `data.roots` 填写快照中各个 `collect_*` 子目录。数据读取器支持这些回合目录链接，仍执行原有完整性校验、去重与按地图划分。

可视化使用训练时相同的预处理和完整 `last.pt`（含 decoder），每个联合样本显示全部三个 agent 的输入三通道、标签/预测三通道、监督 mask、区域概率、区域内偏移和位置回归：

```bash
PYTHONPATH=platform_next/src MPLCONFIGDIR=/tmp/maexp-mpl "$PYTHON" -m maexp.visualization.pretrain \
  --roots <snapshot_collect_1> <snapshot_collect_2> \
  --checkpoint <training_run>/last.pt --count 100 --seed 4 \
  --output platform_next/runs/<new_preview_name>
```

输出 `index.html`、`overview.jpg`、100 张高清 PNG、对应原始张量 NPZ 和 `manifest.json`。PNG 逆归一化显示并标注色标范围，NPZ 保留未经显示截断的标准化张量。样本按地图、批次均衡选择用于检查，不作为无偏评测集；只含 actor 的 checkpoint 不足以展示已训练的地图重建输出。

评测仍使用原有vit_crossatt policy YAML；将checkpoint指向actor.pt，同时设置 `policy.preprocessor.fit_map` 与训练契约一致（四来源训练为true）。
训练场景与评测场景不必相同，日志记录training_scenes；继续复用A*、DWA、目标失败反馈等模块。
本阶段不实现VDA2C或其他RL更新循环；共享actor、可恢复训练和可评测权重为后续RL接入提供基础。

# runs 清理审计（2026-11-06）

审计时 runs 总占用约 3.2 GiB（du，不跟随符号链接）；data_snapshots 合计约 69 MiB。当前训练已按用户要求停止，未删除任何文件。向 Maze MARLlib 训练主进程 PID 1835637 发送 SIGINT 后，主进程及 Ray workers 均退出，GPU 计算进程列表为空。最后记录 iteration 10154；最近保存的是 checkpoint-9900，未观察到停止时新增最终 checkpoint。checkpoint-6600 完整保留，仍用于批准的正式对照评测。停止记录见 runs/vda2c_maze_marllib_legacy_dwa_20261105T045911758526Z/manual_stop.json。

## 优先可清理（可重建，不影响当前评测）

| runs 下相对路径 | 占用 | 判断 |
| --- | ---: | --- |
| `.pretrain_indexes/` | 311 MiB | 训练数据索引缓存，可由原始数据重建；删除后下次预训练会重新扫描索引。 |
| `pretrain_preview_100_20261031/` | 168 MiB | 100 个预训练样本的图片、张量和网页预览，未被当前配置引用；确认不需要保留这次可视化后可删除。 |
| `vda2c_maze_marllib_1learner_1sampler_20261105T043058660408Z/` | 8.9 MiB | 早期 MARLlib 尝试，未发现 checkpoint，当前配置未引用。日志可留作历史，其余可清理。 |
| `data_snapshots/all_completed_20261031/` | 元数据约 31.2 MiB，另有符号链接 | 旧快照两批 episodes.jsonl 与 maze_all_31686 内对应清单的 SHA256 一致；当前配置未引用旧快照。若无需复现旧预览，可删除旧快照本身。不要跟随符号链接删除外部源数据。 |
| 根目录旧 `*.pid` / `*.lock` / `*.launch.log` | 约 2 MiB 日志；锁/PID 很小 | 对应旧任务已经退出，运行控制文件可清理。日志是否保留按历史排障需求决定。 |

前两项合计约 479 MiB；不需要仅为目录整洁而删除仍有价值的结果。

## 需要决定是否保留历史实验

| runs 下相对路径 | 占用 | 判断 |
| --- | ---: | --- |
| `rl_vda2c_maze_epoch40_2gpu_fresh_20261102T113335Z/` | 147 MiB | 已删除的旧 RL 接口实验，232 iteration，包含 actor/best_actor、checkpoint 与曲线；当前配置不依赖。若不再研究旧接口，可归档或清理。 |
| `rl_vda2c_maze_epoch40_2gpu_lr1e4_ent1e3_20261102T142730Z/` | 482 MiB | 同上，1189 iteration；包含不同超参数下的历史结果。两份实验共约 629 MiB。 |
| 当前 MARLlib trial 中除 6600/9900 外的 31 个 checkpoint | 约 1.18 GiB | 技术上不被当前评测引用，但删除将失去后续 checkpoint 对照能力。建议先保留；尚未根据独立评测选出最佳 checkpoint，9900 仅表示最新。不要删除 trial 的 params.json。 |
| `taskexp_maze_all_31686_8gpu/checkpoint_epoch_0010.pt`、`0020`、`0030` | 约 118 MiB | 当前 RL 初始化引用 epoch40，早期 checkpoint 仅用于预训练阶段对照；保留与否取决于是否研究训练过程。 |

## 应保留

- `evaluation/`：本次新建的统一对照评测目录，保存冻结配置、代码指纹、预评测与正式评测输出，不属于本次清理候选。

- `vda2c_maze_marllib_legacy_dwa_20261105T045911758526Z/`（约 1.8 GiB）：当前正式训练产物。至少保留 checkpoint-6600、checkpoint-9900、trial params.json、训练配置和曲线。Tune 状态文件可能仍标记 RUNNING，不代表训练进程仍存活。
- `taskexp_maze_all_31686_8gpu/`（211 MiB）：预训练结果；configs/rl/vda2c_maze.yaml 直接引用 checkpoint_epoch_0040.pt。
- `data_snapshots/maze_all_31686/`（元数据约 37.1 MiB，另有符号链接）：当前预训练配置引用的固定数据成员清单。外部源数据也必须保留。
- `eval_vda2c_checkpoint6600_maze70_79_new_dwa_20261106T013343Z/`（7.8 MiB）：已完成的 1000 回合历史评测、导出的 actor 和配置，作为旧 DWA 基线证据。
- `data_integrity_20261101/`（33 KiB）：869435 个历史样本校验结果，体积很小。
- `collection_5000_snapshot_20261101T035955Z/`（473 KiB）：采集代码与配置快照，保留复现信息成本很低。
- `dlc_submissions/`（5 KiB）：云端提交记录，体积很小。

以上结论检查了当前 configs、README、docs、plans 的引用。大多数占用取自 du（不跟随符号链接）；快照列仅计算常规元数据文件，未把链接指向的外部训练数据当成可释放空间。该清单是清理建议，未执行删除。

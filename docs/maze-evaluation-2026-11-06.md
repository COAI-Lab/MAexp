# Maze 统一评测记录（2026-11-06）

预评测已完成：Voronoi/APF/RRT/ViT 各运行固定测试集前 10 回合，共 40 回合，执行失败为 0。每回合 600 个物理步，统一 raycast_2d、原始 DWA，关闭 A*；ViT 使用 checkpoint-6600。各策略地图、初态、seed、公共条件指纹逐项校验一致。四个独立 CPU 进程均限制数值计算线程为 1；墙钟耗时包含策略和仿真开销，受共享机器负载影响。

| 策略 | 平均覆盖率 | 95% 覆盖成功率 | 碰撞回合比例 | 每回合平均耗时 |
| --- | ---: | ---: | ---: | ---: |
| voronoi | 92.60% | 70% | 80% | 6.72 秒 |
| apf | 94.78% | 90% | 0% | 13.31 秒 |
| rrt | 95.12% | 100% | 0% | 38.95 秒 |
| vit_crossatt | 93.59% | 70% | 10% | 5.10 秒 |

样本仅有 10 回合，不作最终排名。完整路径长度、成功回合的到达阈值步数及每回合记录见 runs/evaluation/maze_comparison_20261106_corrected/preflight/comparison.csv 与 summary.json 中的 run_dir。

初次预跑发现 Maze APF 的 clear_radius=15 会过滤雷达范围内的目标，造成车辆停滞。旧平台 Maze APF 的 clear_disk:false 未要求该过滤；现已用 clear_radius:0 映射“不排除近处前沿”。仅放宽 APF 这一参数的零值校验，没有改动 APF 搜索、DWA 或环境。修正后 APF 独立重跑 10 回合；其他三种策略复用已完成的相同配置和相同算法运行。两个版本的配置、原始结果和代码指纹均保留；对代码指纹的检查确认只有 core/config.py 校验代码变化。失败的初始 APF 基线不进入正式比较表。

回归验证：272 项测试，260 项通过、12 项跳过；Python 3.8/PyTorch 1.9 环境下相关 25 项测试通过，独立代码复核无剩余问题。

正式评测沿用 corrected/frozen_inputs.json 中冻结的输入，将窗口恢复为完整 1000 回合，输出位于 runs/evaluation/maze_comparison_20261106_corrected/full/。状态以该目录 status.json 及各策略 summary.json 为准；完整结果尚未完成，不能把预跑指标当成正式结果。RRT 按预跑均值外推约 11 小时，实际耗时取决于地图、提前终止和机器负载。

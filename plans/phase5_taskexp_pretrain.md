# TaskExp 多目录预训练实施计划

> 使用 executing-plans 在当前已授权共享目录内实施；已有新平台未跟踪且.git只读，不创建worktree或提交。用户新增8卡要求优先于原设计单卡范围。

目标：多个collection目录→三任务预训练→可恢复DDP checkpoint→actor导出→现有policy评测。
设计：[phase5_taskexp_pretrain_design.md](phase5_taskexp_pretrain_design.md)。技术：Python>=3.8、可选PyTorch>=1.9、NumPy、YAML；不引入旧RL栈。

1. [x] 数据适配与共享输入转换：data/taskexp.py、preprocessors/vit_crossatt.py；测试多目录、重复回合、GT未知mask、世界坐标及在线/离线一致性。
2. [x] 可训练actor与TaskExp模型：models/vit_crossatt.py、models/taskexp.py；测试邻居batch隔离、有效梯度、三任务损失和全mask。
3. [x] checkpoint兼容：models/checkpoint.py、learned/vit_crossatt.py；测试原生导出往返、旧RLlib保持、TaskExp权重与形状校验。
4. [x] 配置与DDP训练：pretrain/config.py、taskexp.py、launch_8gpu.sh、__main__.py；测试小批次训练恢复、尾部梯度累积、多进程指标和保存协调。
5. [x] 示例与验收：真实多目录输入审计、短程训练/权重评测、8进程可用设备验证、全套回归和独立代码审查，更新README/platform.md。

审查重点：重复回合跨split泄漏；输入几何契约被忽略；按卡有效标签数不等的梯度归约；最后一个累积窗口；恢复训练随机数/数据签名；DDP某rank失败使其他rank等待。

## 进展

- 初始检查：已有四场景schema2批次，Indoor另有compact批次50样本，与原五图批次中的Hometown重合。示例使用这两个真实目录并去重；不把重放副本当新增训练数据。

- 用户新增需求：Maze、Random3、Outdoor 各采集10回合，与已有Indoor联合预训练。覆盖原单来源限制；每条记录保留各自车辆尺寸/地图几何，训练统一fit_map=true；每场景独立按地图划分。采集5图×2回合，seed104起，1000步上限。
- 硬件检查：宿主机只有1张L20。交付默认8进程启动器，实际训练采用1GPU×8次累积，等效batch64；8进程CPU验证DDP正确性，不能声称已验证8张GPU。
- 数据/模型/训练单测通过：断点恢复与连续训练权重完全一致；全套193项通过（5项环境跳过）。两个Indoor目录221文件去重后171样本。
- 保持现有共享工作区，不提交、不创建worktree；目录原先未跟踪且.git只读。

- 完成独立审查：两项P2已写复现测试并修复；metadata/GT分辨率不一致现在直接拒绝，所有输入几何加入指纹；weights_only和safe_globals分别探测。原生权重读取同时保证不改变Torch RNG。
- 原生actor已通过Maze40步仿真（三车无碰撞）；旧权重oracle的输入、logits、解码最大误差均0。TaskExp原生model字典+Namespace导入和未知键拒绝测试通过。
- 8进程CPU与单进程等效batch对照：有效标签数一致；Adam一阶矩在rtol1e-4/atol1e-6内一致。理论零梯度的attention key bias受浮点归约与Adam epsilon放大，逐参数严格一致不作为分布式正确性指标。没有修改训练算法来迎合该比对。
- 首轮真实四来源20epoch训练已完成；进度以runs/pretrain_four_sources/training_1gpu/summary.json为准。

- 训练结束：20轮、420个optimizer更新；最终结果runs/pretrain_four_sources/result.json。两套环境各197项测试全部通过；最佳验证轮次9，加权loss 2.244594。

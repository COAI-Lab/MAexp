# P5：TaskExp 预训练与共用 policy 模型设计

日期：2026-10-29。状态：已实现。后续用户要求覆盖下文最初单来源范围：Maze、Random3、Outdoor各新增10回合，与已有Indoor四来源联合训练；采集仍单来源，训练按每条数据的地图几何/车辆尺寸适配。默认8卡启动脚本已提供，当前机器只有1卡，实际使用梯度累积训练。

## 已确认范围

用户本轮选择先完成 TaskExp 预训练与 policy 架构，为后续强化学习共用模型打好基础。本轮交付应是可运行的训练、恢复、权重加载和仿真评测闭环，不以复制模型文件或空接口作为完成。后续在线强化学习算法另行迁移。

遵守现有约定：单 YAML 入口；复用当前环境、DWA、A*、PolicyDecision(goals)、ViT 主干与采集 loader；原 MAexp/TaskExp 代码及已有数据只读保留。采集文件精简仍是单独讨论，本次不修改采集 schema。

## 代码依据

- TaskExp/TaskExp_pretrain.py：训练入口、AdamW、有效 batch 学习率缩放、warmup/cosine、梯度累积、AMP、checkpoint。
- TaskExp/engine_pretrain.py：train_one_epoch_ours。
- TaskExp/util/model_cross.py：maae_base / MultiAgentAutoencoder；4层 self-attention、2层 cross-attention，128维编码，8层128维地图 decoder。
- TaskExp/util/dataset.py：旧 .pt 的 input/label/GT/Return，固定目录1–10扫描及归一化。
- MAexp/env_utils/agent_ft_v2.py：GT来自真实空闲/边界和车辆位置，经与输入相同的局部转换；不是融合观测图。
- platform_next/src/maexp/models/vit_crossatt.py：已迁移同源 actor，当前仅返回68维动作分布参数。
- policies/preprocessors/vit_crossatt.py：独立历史、通信邻居、世界图缩放/居中、目标逆投影。
- data/collection.py：schema2 的全局独立输入、边界GT、training_mask、地图尺寸和原点。

## 实现选择与取舍

推荐在现有纯 PyTorch 模型上扩展训练所需特征出口，训练包装器组合地图 decoder 和损失；policy 继续负责观测历史、目标解码与导航反馈。训练器负责梯度、优化器、数据批次和保存恢复。

整体复制旧 TaskExp 将引入第二套 actor/输入转换和修改过的 timm 依赖，容易造成训练与评测不一致。仅增加目标模仿会遗漏用户指定的 TaskExp 地图预测和位置估计。本设计采用共用 actor 的三任务迁移方案，这是实现建议，尚未把它记为用户已批准的具体设计。

支持 CPU / 单 GPU / 单机8卡 DDP、梯度累积与断点恢复；在线 VDA2C 更新不在本轮验收范围。原生数据由单一 scene 来源组成，可含多图、多批次；不增加多源地图混采。数据入口接受多个collection批次根目录，记录去重和来源；按同一回合分组划分训练/验证，重复采集副本不能跨集合泄漏。8卡主启动脚本放在src/maexp/pretrain内。

## 组件职责

| 文件/目录 | 职责 |
| --- | --- |
| models/vit_crossatt.py | 共用 actor：特征编码、邻居注意力、动作参数及位置预测；保留现有权重键名 |
| models/taskexp.py | 组合 actor、地图 decoder，提供训练输出与分项损失 |
| policies/preprocessors/vit_crossatt.py | 抽取可被在线观测与离线历史共用的图像转换、邻居排序和坐标变换 |
| data/taskexp.py | 使用 load_sample/load_sample_metadata，按训练 mask 组织联合样本，生成输入和监督标签 |
| pretrain/taskexp.py | 优化、学习率、AMP、梯度累积、训练/验证指标和恢复训练 |
| models/checkpoint.py | 保留旧 RLlib 加载，增加原 TaskExp .pth 导入和原生 actor checkpoint 加载/校验 |
| core/config.py、__main__.py | 增加 pretrain 模式和校验，转发到训练入口 |
| configs/taskexp_maze_pretrain.yaml | 首个可运行预训练配置，参数全部显式可查 |

训练 forward 接口允许批量联合样本；不同样本的邻居索引必须隔离，通信断连不得跨车读取特征。训练模型实例独立创建；不可解冻或更新当前 load_actor 的全局缓存推理实例。暂不建立未实现的 RL 框架注册器。

## 数据转换与监督

1. 输入读取当前 schema2 的 compact 布局及 loader 已支持的历史 schema2 布局。schema1 融合图不得冒充独立输入；旧 TaskExp .pt 数据转换不作为首版入口。
2. 由 metadata 的 origin/resolution/map_bounds 将采集画板对齐至模型使用的世界栅格。采集画板的1米外扩不计入地图缩放尺寸。负原点、矩形地图、小数分辨率均需覆盖。
3. 静态输入只用各车自身 input 通道0/1；车辆位置通道根据保存的 states、通信关系、采集配置中的车辆几何重建，以保持在线输入的车身/雷达中心语义。原生采集中的位置单元与在线网络位置通道的编码不同，不能直接归一化后使用。
4. Maze/Random 可选择原125格模式；fit_map模式按物理地图尺寸缩放到125×125，再按后轴居中，沿用124→128与归一化。目标和位置监督使用同一正向坐标变换，评测按同一变换逆投影。
5. 一个联合样本保留全部车辆观测作为上下文。training_mask决定哪些车辆贡献监督损失；未通过筛选的车仍可成为符合通信条件的邻居。
6. 目标监督是最终探索目标 goals，不替换成 A* waypoints 或 next_state。超出模型局部125格窗口的目标沿用旧实现裁到窗口边缘，并统计被裁目标数。无有效区域或标签被动作屏蔽的目标不计算区域损失，记录计数，避免大常数假损失。
7. GT通过同一几何变换生成三通道预测标签：空闲、边界、车辆位置。静态GT==0为未标注，屏蔽对应两通道损失；位置通道采用全部车辆几何作监督，GT不进入actor输入。缩小保留细边界、边界优先；有效区域mask同步转换，避免插值把未标注区当成监督。
8. 原始点云未保存，离线只可依据已有栅格重建，不能声称与所有原始传感器点逐位等价。对齐格点的合成数据及真实样本将验证在线/离线转换；不能对齐时明确报错或记录所用栅格投影规则，不能静默移动目标。

## 模型与损失

复用当前 actor 的120项参数命名；新增特征出口不改变已有默认 forward 的68维结果。新建模型按旧 TaskExp 初始化线性层、tokens和固定sin/cos位置嵌入；mask_conv置1并冻结。训练输出包含区域logits、连续偏移参数、位置预测和地图patch预测。

默认损失权重：区域负对数似然1、地图重建MSE 1、位置MSE 1、连续偏移Gaussian NLL 0。旧代码默认没有把连续偏移损失加入总损失，故本次保持默认0，可由YAML显式启用；默认预训练不声称连续偏移头已经学好。Return沿用采集筛选语义，不默认新增critic或回报加权损失。

区域标签按8×8网格生成；连续偏移标签遵守当前 decode_goals 的符号和尺度。位置监督为模型坐标/125，支持不同场景物理尺度。

旧预训练的区域mask阈值为100，现有RL actor为125。训练配置显式记录阈值，预训练默认100；原生checkpoint保存该值，评测自动使用checkpoint契约。旧RLlib checkpoint继续用125，不能因训练入口加入而改变原评测行为。原TaskExp checkpoint默认按100导入，并记录推断来源。

## 配置与运行

继续使用 `python -m maexp --config ...`。`experiment.mode: pretrain`选择独立训练配置校验；不要求无关的环境步进/local planner配置。`pretrain`包含数据批次路径、batch_size、epochs、device、seed、num_workers、AdamW参数、学习率/warmup、accumulation、可选AMP、损失权重、checkpoint间隔和resume路径。`model`包含架构、输入契约及可选初始化checkpoint。

数据来源的map_bounds、车辆几何和栅格信息来自采集元数据/配置；混入不同scene或不兼容模型契约的批次应报错。训练验证按episode或地图划分，不能随机拆相邻采样帧造成泄漏；很小的数据集可显式关闭验证并记录。一个epoch末尾不足累积步数的梯度仍要执行，指标按有效监督数归约。

首个示例引用现有Maze采集批次。实际验收只进行少量优化步和短程评测；不自动启动4000epoch或后台长期训练。

## Checkpoint 契约

- 原生完整训练checkpoint：版本、模型结构/输入契约、actor与decoder权重、optimizer、scheduler或其步数、AMP scaler、epoch/global_step、随机数状态、训练配置与数据来源摘要。原子写入，支持明确恢复。
- actor导出：单文件、只含推理权重和必要契约/来源，现有 policy.model.checkpoint 可以直接使用，无需伪造RLlib params.json。
- init_checkpoint仅初始化模型；resume恢复训练状态，两者互斥。恢复时检查数据、优化器和输入契约，避免静默改训练设置。
- 导入原TaskExp .pth时明确识别actor与decoder，逐键逐shape校验；不使用无条件strict=False吞掉缺失actor权重。
- 不把多义checkpoint目录自动猜成某个文件；训练示例使用明确文件路径。

## 验收与完成条件

1. 合成数据证明目标编码/解码、负原点/矩形地图变换、GT未知mask、通信隔离、跨batch邻居隔离、训练mask有效。
2. 同输入旧actor数值回归继续通过；训练输入与在线输入共享转换，原Maze/Random和已接入A*评测不回归。
3. 模型前向/反向有限，各启用任务对应参数有梯度；全mask样本不产生NaN，未启用偏移损失不伪称偏移训练。
4. CPU短程训练产生checkpoint；恢复后步数、优化器、学习率及随机状态正确；actor导出重新加载与训练实例eval输出相符。
5. 原TaskExp权重导入核验结构；若工作区没有旧预训练权重，报告这一限制，不把旧RLlib权重冒充预训练checkpoint。
6. 四类现有真实采集数据各至少读取一个样本做前向/损失验证；Maze做短程真实训练并用导出权重运行现有仿真/评测。结果保存在runs下，明确短程检查不代表探索质量训练完成。
7. 完整回归通过，README/platform.md说明启动方式、产物、兼容性和本轮尚不支持的多GPU/RL部分。

## 供审阅的实现决定

需要审阅的主要取舍是：共用当前actor而非复制旧依赖栈；单设备训练先闭环；沿用旧默认三任务权重；按照新GT语义屏蔽未标注区域；原生checkpoint保留输入和动作mask阈值契约。本设计不改变此前单地图来源采集的决定。

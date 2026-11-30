# MAexp 依赖补丁

本目录保存当前补丁的完整源文件副本。覆盖入口为 [scripts/apply_patches.py](../scripts/apply_patches.py)，文件保留原始内容及已有版权声明，不作为 `maexp` Python 包的一部分导入。**应用脚本尚未执行或测试，留待后续统一验证。**

在已安装对应依赖的 Python 3.8 Conda 环境中，从仓库根目录执行：

```bash
"$PYTHON" scripts/apply_patches.py --check
"$PYTHON" scripts/apply_patches.py --apply
# 如需恢复，使用 --apply 输出的本次备份目录。
"$PYTHON" scripts/apply_patches.py --restore /absolute/path/to/backup-directory
```

`PYTHON` 指向依赖所属环境的解释器。版本检查、备份位置、覆盖及恢复行为见[安装说明](../README.md#安装依赖后应用本仓库的补丁)。

```text
patches/
├── legacy_maexp/           # 旧 modify.py 直接覆盖的 12 个文件
│   ├── marllib/            # 按 site-packages 内的目标路径组织
│   ├── ray/
│   └── timm/
├── marllib_1_0_3/
│   └── rllib/              # MARLlib add_patch 使用的 6 个 Ray 补丁源文件
└── manifest.json           # 来源、目标路径、旧应用阶段、字节数和 SHA-256
```

## 来源与目标

`legacy_maexp/` 来自旧 MAexp 的 `env_utils/Changed_file/`，以旧 `modify.py` 中的目标路径存放。以下各路径均相对 Python 环境的 `site-packages/`：

| 文件 | 当前新平台中的作用 |
| --- | --- |
| `marllib/patch/rllib/utils/exploration/ornstein_uhlenbeck_noise.py` | 补齐 MARLlib 1.0.3 发布包缺失的补丁源文件，使旧官方补丁命令可完整执行；VDA2C 本身不使用 OU 探索。 |
| `marllib/marl/algos/utils/mixing_critic.py` | 当前 VDA2C 仍需要其完整 Dict observation 维度计算。 |
| `marllib/marl/models/configs/vit.yaml` | 旧模型配置；当前直接注册自有模型。 |
| `marllib/marl/algos/utils/centralized_critic.py` | 旧 centralized critic 修改，当前 VDA2C 不走此分支。 |
| `marllib/marl/algos/core/CC/mappo.py` | 旧 MAPPO 修改，当前未集成该算法。 |
| `marllib/marl/algos/core/CC/matrpo.py` | 旧 MATRPO 修改，当前未集成该算法。 |
| `marllib/marl/algos/utils/trust_regions.py` | 旧 TRPO 修改，当前未集成该算法。 |
| `ray/rllib/utils/torch_ops.py` | 旧张量转换兼容修改；是否可以移除仍需独立训练验证。 |
| `ray/rllib/env/base_env.py` | 旧 encoder 传递接口。 |
| `ray/rllib/evaluation/sampler.py` | 旧 encoder 传递接口。 |
| `timm/models/vision_transformer.py` | 旧 Attention 模型；新平台模型实现在 `src/maexp/models/`。 |
| `timm/models/layers/helpers.py` | 旧 timm 兼容修改。 |

`marllib_1_0_3/rllib/` 来自已审查的 MARLlib 1.0.3 安装目录中的 `marllib/patch/rllib/`，包含：

- `execution/replay_buffer.py`
- `execution/train_ops.py`
- `models/preprocessors.py`
- `policy/rnn_sequencing.py`
- `policy/torch_policy.py`
- `utils/exploration/ornstein_uhlenbeck_noise.py`

这些源文件的最终目标为 `site-packages/ray/rllib/` 下的同名相对路径。复制的是普通文件，不是当前环境中的绝对符号链接。前五个文件此前已与缓存的 MARLlib 1.0.3 wheel 核对一致；OU 文件来自旧 MAexp 的补齐版本，**不属于原始 wheel 已包含的文件**。

OU 文件在两个目录中各有一份，内容相同：一份记录旧脚本补齐 MARLlib 源文件的步骤，一份使六个 Ray 补丁源文件完整。`manifest.json` 分别记录两个目标，后续安装工具应按应用阶段处理。

## 应用顺序与验证边界

旧安装顺序是：先补齐 OU 源文件，再执行 MARLlib 的六个 Ray 补丁，最后覆盖其余 11 个自定义文件。新脚本按清单中的阶段排序执行，并直接复制普通文件到最终目标，不调用旧官方符号链接工具。

`manifest.json` 中的 SHA-256 只证明本目录副本与审查时的源文件内容相同，不代表每个补丁都是新平台运行必需，也不代表已完成干净环境安装验证。脚本据此检查源文件并记录备份；应用和恢复功能仍待验证。

## 许可

项目的 MIT 许可不替代第三方文件的原有许可与归属。保留各文件已有声明；MARLlib 许可见 [MARLlib-MIT.txt](../LICENSES/MARLlib-MIT.txt)，timm 相关许可见 [timm-APACHE-2.0.txt](../LICENSES/timm-APACHE-2.0.txt)。Ray 相关代码沿用其上游 Apache-2.0 许可，Apache-2.0 全文亦包含于后者。

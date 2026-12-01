# 从 T2 合成 FLAIR：收敛布朗桥流匹配与病灶级幻觉审计

本项目在 BraTS 2021 上构建受试者级防泄漏基准（300 训练 / 30 验证 / 100 冻结测试），系统比较五种 T2→FLAIR 合成方法（UNet-L1、pix2pix、SelfRDB、噪声起点流匹配 F0、T2 起点布朗桥流匹配 F1），结合脑区图像质量指标、独立分割器的病灶级幻觉指标以及评测器模糊偏差审计，提供可复现的代码、固定受试者划分、配置、论文源码与中文项目报告。

```bash
git clone --branch main https://github.com/CristinaAsuna/medical_data_t2_to_flair.git
cd medical_data_t2_to_flair
```

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 获取 BraTS 2021 并准备数据 | [数据来源、目录和预处理](docs/DATA.md) |
| 从头训练或用已有固定权重复评 | [环境安装、权重、配置和运行命令](docs/PIPELINE.md) |
| 了解研究创新、收敛分析、实验与消融 | [中文项目报告](docs/PROJECT.md) |
| 查看 IEEE TMI 论文 PDF、源码、图表与作图脚本 | [论文 PDF](paper/main.pdf) · [论文 LaTeX (v4)](paper/main.tex) · [论文图表与数据](paper/) |
| 查看训练曲线与实验归档摘要 | [实验目录](experiments/)，图位于各实验的 `figures/` |
| 查看论文写作参考 Skill | [论文写作 skill](third_party/research-paper-writing/SKILL.md) |

当前公开版提供从头训练与复现论文图表所需的全部代码、配置、划分与归档 JSON。固定权重暂未公开，归档指标可在报告与论文中查阅。

### 核心结果摘要（30 例 `main_val`）

- **收敛滞后分析（[convergence.pdf](paper/figures/convergence.pdf)）**：在共享 63.2M 2.5D UNet 骨干与同一监测规则下，`UNet-L1`（40k 达峰 `20.78 dB`）与 `F0`（35k 达峰 `20.52 dB`）在 50k 步前即进入平台期；而随机布朗桥 `F1` 在 50k 仍在陡升，至 **80k 步收敛**（峰值 `21.09 dB`，100k 饱和变化 `-0.011 dB`）。
- **收敛态帕累托最优**：`F1@80k` 在 10 项图像与病灶指标中拿到 **3 项第一、5 项第二**——PSNR `19.13 dB`（恒等 T2 `11.90 dB`）、LPIPS `0.076`（显著清晰于 `UNet-L1` 的 `0.103`, $p=5.6\times 10^{-9}$）、全场最高病灶 Dice `0.829`（距真实 FLAIR 上界 `0.838` 仅差 `0.010`）、最低漏检率 `0.202`、最低漏检病灶数 `0.23` 与最高小病灶召回率 `22%`（`F0` 为 `12%`），并在双评测器下大幅领先 `pix2pix` 和 `SelfRDB`。
- **评测器模糊偏差审计**：已知答案扰动与逐例清晰度匹配表明，标准冻结分割器 `S_eval` 偏爱模糊图像（`UNet-L1` 在清晰度匹配后的 4 项非劣效检验仅通过 1 项）；15 格抗扰动敏感性分析（`S_eval` vs `S_eval_robust`）出现 0 格方向反转、3 格显著性变化（均在接近方法之间）。

完整对比表、消融实验、局限性与复现细节见 [中文项目报告](docs/PROJECT.md) 与 [论文源码](paper/main.tex)。SelfRDB 上游代码许可与版本信息见 [LICENSE](third_party/SelfRDB/LICENSE) 和 [UPSTREAM.txt](third_party/SelfRDB/UPSTREAM.txt)。

# 面向 T2→FLAIR 合成的布朗桥流匹配与经审计的病灶级幻觉评测

本项目在 BraTS 2021 上构建严格受试者级防泄漏基准（300 训练 / 30 验证 / 100 冻结测试），系统对比五种 T2→FLAIR 合成范式——**U-Net ($\ell_1$)**、**pix2pix**、**SelfRDB**、噪声起点条件流匹配 **CFM-Noise** 与 2.5D 布朗桥流匹配 **BBFM（本文方法）**，结合全脑图像保真度、独立分割器 $\mathcal{S}$ 的病灶级幻觉指标以及抗扰动分割器 $\mathcal{S}^{\mathrm{rob}}$ 的模糊偏差审计，提供可复现的代码、固定受试者划分、配置、IEEE TMI 论文 PDF/源码与中文项目报告。

```bash
git clone --branch main https://github.com/CristinaAsuna/medical_data_t2_to_flair.git
cd medical_data_t2_to_flair
```

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 获取 BraTS 2021 并准备数据 | [数据来源、目录和预处理](docs/DATA.md) |
| 从头训练或用已有固定权重复评 | [环境安装、权重、配置和运行命令](docs/PIPELINE.md) |
| 阅读完整中文项目报告（创新、收敛、实验与消融） | [中文项目报告](docs/PROJECT.md) |
| 查看 IEEE TMI 论文 PDF、LaTeX 源码与作图脚本 | [论文 PDF](paper/main.pdf) · [论文 LaTeX](paper/main.tex) · [论文图表与数据](paper/) |
| 查看训练曲线与归档实验摘要 | [实验目录](experiments/)，图位于各实验的 `figures/` |
| 查看论文写作参考 Skill | [论文写作 skill](third_party/research-paper-writing/SKILL.md) |

当前公开版提供从头训练与复现全部论文图表所需的完整代码、配置、划分与归档 JSON。固定权重暂未公开，所有归档指标均可在论文与报告中查阅。

### 核心发现摘要（30 例验证队列）

- **跨范式收敛滞后（[convergence.pdf](paper/figures/convergence.pdf)）**：在共享 63.2M 2.5D U-Net 骨干与同一监测规则下，**U-Net ($\ell_1$)**（40k 达峰 `20.78 dB`）与 **CFM-Noise**（35k 达峰 `20.52 dB`）在 50k 迭代前即达平台期；而随机布朗桥 **BBFM** 在 50k 仍在陡升，至 **80k 迭代收敛**（峰值 `21.09 dB`，100k 饱和变化 `-0.011 dB`）。
- **收敛态帕累托最优**：**BBFM** 在 10 项图像与病灶指标中拿到 **3 项第一、5 项第二**——PSNR `19.13 dB`（源 T2 恒等参考 `11.90 dB`）、LPIPS `0.076`（显著清晰于 U-Net ($\ell_1$) 的 `0.103`, $p=5.6\times 10^{-9}$）、全场最高病灶 Dice `0.829`（距真实 FLAIR 上界 `0.838` 仅差 `0.010`）、最低漏检率 `0.202`、最少漏检病灶 `0.23` 与最高小病灶召回率 `22%`（CFM-Noise 为 `12%`），且在双评测器下大幅领先 pix2pix 与 SelfRDB。
- **下游分割评测器模糊偏差审计**：已知答案扰动与逐例清晰度匹配表明，标准冻结分割器 $\mathcal{S}$ 偏爱模糊影像（清晰度匹配后 U-Net ($\ell_1$) 四项病灶非劣效检验仅通过一项）；15 格敏感性分析（$\mathcal{S}$ vs $\mathcal{S}^{\mathrm{rob}}$）出现 0 格方向反转、3 格显著性变化（均位于接近方法之间）。

完整定量对比表、消融实验、定性失败剖析与复现细节见 [中文项目报告](docs/PROJECT.md) 与 [论文 PDF](paper/main.pdf)。SelfRDB 上游代码许可与版本信息见 [LICENSE](third_party/SelfRDB/LICENSE) 和 [UPSTREAM.txt](third_party/SelfRDB/UPSTREAM.txt)。

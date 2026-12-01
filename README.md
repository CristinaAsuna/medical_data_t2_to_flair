# 从 T2 合成 FLAIR：病灶保真度与合成影像质量

本项目在 BraTS 2021 上比较五种 T2→FLAIR 合成方法，用脑区图像指标和独立分割器的病灶指标检查同一批合成结果。代码、固定受试者划分、主要配置和归档结果摘要随仓库提供。

```bash
git clone --branch main https://github.com/CristinaAsuna/medical_data_t2_to_flair.git
cd medical_data_t2_to_flair
```

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 获取 BraTS 2021 并准备数据 | [数据来源、目录和预处理](docs/DATA.md) |
| 从头训练或用已有固定权重复评 | [环境安装、权重、配置和运行命令](docs/PIPELINE.md) |
| 了解研究背景、实验和贡献 | [中文项目报告](docs/PROJECT.md) |
| 查看原论文稿、已有图表和作图脚本 | [论文 LaTeX](paper/main.tex) · [论文图表材料](paper/) |
| 查看训练曲线和定性结果 | [实验目录](experiments/)，图位于各实验的 `figures/` |
| 使用论文写作规范和参考材料 | [论文写作 skill](third_party/research-paper-writing/SKILL.md) |

当前公开版提供从头训练所需的代码、配置和命令。固定权重暂未公开，归档指标可在报告中查阅。

在 30 例 `main_val` 上，F1 布朗桥从 T2 出发，50k 步训练得到 18.939 dB PSNR、0.0822 LPIPS 和 0.8192 Dice，续训至 80k 得到 19.135 dB、0.0758 和 0.8288。横向比较使用 50k 更新步数。相对 F1@50k，UNet-L1 的 PSNR 高 0.458 dB，F1 的 LPIPS 低 0.0205，病灶 Dice 配对差的置信区间跨零。完整对照和消融见 [项目报告](docs/PROJECT.md)。

发布快照来自研究提交 [f2f3a02](https://github.com/CristinaAsuna/medical_data_t2_to_flair/tree/f2f3a02ca5e5a8906dfde133dd5eef34f78ae910)。[trunk-v1](https://github.com/CristinaAsuna/medical_data_t2_to_flair/tree/trunk-v1) 标记实验室锁定 80k 主干时的版本。参考结果 JSON 保留归档指标、运行和源提交信息。SelfRDB 上游代码的许可和版本见 [LICENSE](third_party/SelfRDB/LICENSE) 和 [UPSTREAM.txt](third_party/SelfRDB/UPSTREAM.txt)。

原论文稿保留研究归档版本，最新实验状态以[中文项目报告](docs/PROJECT.md)为准。已保存的图表随仓库提供。重绘定性图需要重新生成对应推理缓存和切片导出文件。

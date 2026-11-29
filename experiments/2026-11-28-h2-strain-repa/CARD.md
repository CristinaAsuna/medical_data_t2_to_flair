# 2026-11-28-h2-strain-repa

类型：ablation　状态：done（2026-11-29，待用户核对）

## 问题
在 F1 上加病灶感知的表征对齐（冻结的 S_train 编码真实 FLAIR，生成器中间特征经 MLP 投影后与之对齐，REPA 式），同样 50k 步，main_val 上漏检率（H2 主终点）相对 F1@50k 降多少，假阳性体积是否非劣（+10%）？

## 影响的决定
- F1+对齐 − F1@50k 的漏检率配对均值差 <0 且 95% CI 上界 <0，假阳性体积非劣（单侧 95% 上界 < F1@50k 均值的 10%），Holm（与 H1 一起）后仍显著：H2 成立。论文的方法贡献为"病灶感知表征对齐"；按 UNet-L1 卡片规则开 UNet-L1+对齐对照卡片，再决定是否加到"从回归结果出发的桥"上。
- 否则：H2（对齐做法）不成立，作为阴性结果报告；下一张卡片改用更直接的病灶加权损失（α=5）检验 H2。

## 预测
- agent：漏检率从 0.214 降到 0.19–0.20（差 −0.01 到 −0.03），假阳性体积在 +10% 以内，PSNR 相差 0.3 dB 以内；训练更快收敛（20k 步 val_psnr 高于 F1 同期的 18.66）。
- 用户：（待填）

## 推翻条件
漏检率差的点估计 ≥0（对齐没有让漏检变少）：agent 的预测被推翻。

## 相对主干的改动
configs/exp/2026-11-28-h2-strain-repa.yaml：只加 `train.repa`（默认关闭的开关，src/t2flair/repa.py）。老师为共享的 S_train（BasicUNet，seed 1，last.pt，冻结，只读 main_train 真实 FLAIR 训练过），取 down_3 特征（24×24×128）；生成器取 down_blocks[3] 输出（24×24×512），经 3 层 1×1 卷积 MLP（隐层 1024，SiLU）投影到 128 维；损失 = 1 − 逐位置余弦相似度均值，权重 λ=0.5，所有 t 都加。投影头参与优化与 checkpoint，推理不用老师。其余（F1 σ=0.5、2.5D 条件、bs 64、50k 步、推理 50 步、last.pt）同主干。评测仍只用 S_eval（SegResNet，seed 2），与老师架构和种子都不同。

## 评测
同 PIPELINE.md §4（main_val，50 步，seed 0，last.pt）。主比较（A=F1+对齐，B=F1@50k）：
`python -m t2flair.compare pair --a experiments/2026-11-28-h2-strain-repa/result.json --b scratch/eval/f1_step50k_result.json --name repa_vs_f1_50k --primary miss_rate:lower --noninf fp_volume:lower:10% --metrics psnr ssim mae lpips dice hd95 fp_lesions missed_lesions lesion_detection --into experiments/2026-11-28-h2-strain-repa/result.json`
Holm：与 F0 卡片的 `f1_50k_vs_f0` 主终点一起校正。其余指标、与 UNet-L1/F0 的比较均为探索性。

## 计算和存储预算
1×A100 80G（bme_a10080g）。老师前向和投影头约增加 10% 开销，50k 步约 11.5 h，推理与评测约 1 h，合计约 13 GPU 小时。存储上限 5 GB。超过 20 h、出现 NaN、对齐损失 5k 步后不降，或 20k 步 val_psnr 不比恒等基线高 3 dB 就停下来问。

## 要保存的产物
result.json；figures/val_samples.png；figures/train_curve.png；runs/<id>/model/checkpoints/last.pt 和 best.pt（诊断，含投影头）；main_val 推理缓存（50 步，seed 0）。

## 结果
- 作业 4372417，main_val 30 例。相对 F1@50k，漏检率配对均值差 −0.0024，95% CI [−0.0186, +0.0122]，Wilcoxon p=0.53。与 `f1_50k_vs_f0` 一起做 Holm 校正后 p=0.53。
- 假阳性体积差的单侧 95% 上界为 +292 体素，高于允许的 +123 体素，非劣效未通过。第一版未达到两项预设门槛。逐病例配对结果见 `result.json`。

### 这个实验不能说明什么

老师特征经 LeakyReLU 后几乎全正，正式训练的对齐损失在约 2.5k 步已降到 0.029，对齐信号近乎为空。这一版实现有缺陷，结果无法判断具有有效对齐信号的方案能否降低漏检。修正版见 `2026-11-29-h2-repa-centered`。

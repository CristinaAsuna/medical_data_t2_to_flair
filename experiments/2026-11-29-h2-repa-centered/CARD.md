# 2026-11-29-h2-repa-centered

类型：ablation　状态：stopped（2026-11-30 用户决定：中途停止，不续训、不评测）

## 问题
把第一版 H2（2026-11-28-h2-strain-repa）的老师特征做实例中心化后，F1+对齐在 main_val 上漏检率（H2 主终点）相对 F1@50k 降多少，假阳性体积是否非劣（+10%）？

## 为什么重做（运行前即可发现的实现缺陷，不是看结果调参）
第一版老师特征经过 LeakyReLU 几乎全为正，任意两组特征余弦都很高：投影头只要输出均值方向，1−cos 就约 0.03（第一版 0–5k 步中位数 0.029），对齐几乎不携带病灶信息。中心化后同一常数方向的余弦约为 0（tests/test_core.py 有对应诊断测试）。第一版结果照常报告为"有缺陷的实现"，不删除。

## 影响的决定
- 修正版 − F1@50k 的漏检率配对均值差 <0 且 95% CI 上界 <0，假阳性体积非劣（单侧 95% 上界 < F1@50k 均值的 10%），Holm（与 H1、第一版 H2 共 3 个主终点）后仍显著：H2 成立，论文方法贡献为"病灶感知表征对齐"，并开 UNet-L1+对齐对照卡片。
- 否则：表征对齐这条路在本项目中止，H2 作为阴性结果报告（两版都报）；下一张卡片用病灶加权（α=5）检验 H2。

## 预测
- agent：漏检率比 F1@50k 低 0.01–0.02，假阳性体积在 +10% 以内；因对齐项量级变大（1−cos 预计从 0.3 以上起步），PSNR 可能低 0–0.3 dB。
- 用户：（待填）

## 推翻条件
漏检率差的点估计 ≥ −0.005（修正后仍几乎没有作用）：agent 的预测被推翻。

## 相对主干的改动
configs/exp/2026-11-29-h2-repa-centered.yaml：与第一版 H2 完全相同（S_train down_3 老师、生成器 down_blocks[3]、3 层 1×1 MLP 投影、λ=0.5、所有 t），只加 `teacher_center: true`。评测仍只用 S_eval（SegResNet，seed 2）。

## 评测
同 PIPELINE.md §4（main_val，50 步，seed 0，last.pt）。主比较（A=修正版，B=F1@50k）：
`python -m t2flair.compare pair --a experiments/2026-11-29-h2-repa-centered/result.json --b scratch/eval/f1_step50k_result.json --name repa_centered_vs_f1_50k --primary miss_rate:lower --noninf fp_volume:lower:10% --metrics psnr ssim mae lpips dice hd95 fp_lesions missed_lesions lesion_detection --into experiments/2026-11-29-h2-repa-centered/result.json`
Holm：与 `f1_50k_vs_f0` 和第一版 `repa_vs_f1_50k` 一起校正。与第一版 H2、UNet-L1、F0 的比较为探索性。

## 计算和存储预算
1×A100 80G（bme_a10080g），约 13 GPU 小时，存储上限 5 GB。开跑前 smoke 必须看到对齐损失前 50 步的记录 >0.3 且随后下降，否则停下（说明中心化没生效）。正式运行中超过 20 h、出现 NaN、10k 步 val_psnr 比 F1 同期（17.49）低 1 dB 以上，就停下来问。
Smoke 4375949 已通过（第 50/1000 步 align 0.84266/0.04946，1.350 it/s，14 分 03 秒，退出码 0）。正式作业内检查 10k 步 PSNR 和非有限值，Slurm 限时 20 h。

## 要保存的产物
result.json；figures/val_samples.png；figures/train_curve.png；runs/<id>/model/checkpoints/last.pt 和 best.pt（诊断，含投影头）；main_val 推理缓存（50 步，seed 0）。

## 结果
- 正式作业 4376116 在约 38.6k 步时被取消（2026-11-29 22:14），没有 main_val 推理和 result.json；用户决定不续训，卡片停止。预设门槛未检验，不算 H2 成立，也不算阴性结果。
- 这个实验不能说明什么：中心化后的有效对齐信号能否降低漏检。论文只报告第一版（有缺陷的实现）和本版"中途停止、未评测"；表征对齐路线不再继续，H2 改由病灶加权（α=5）检验。

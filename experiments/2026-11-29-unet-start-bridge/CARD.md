# 2026-11-29-unet-start-bridge

类型：ablation　状态：queued

## 问题
用冻结 UNet-L1 的 FLAIR 初稿替代 F1 的 T2 起点，能否改善像素精度，并在相同第二阶段预算下提供额外的感知质量收益？

## 影响的决定
- 桥相对原 UNet-L1 的 PSNR 优效，且相对一步修正器的 LPIPS 优效、PSNR 非劣：进入多步方案复核，同时检查病灶结果。
- 未通过时，若一步修正器相对原 UNet-L1 的 PSNR 优效，优先保留一步方案；否则保留原 UNet-L1，回到病灶加权的设计。

## 预测
- agent：桥相对原 UNet-L1 的 PSNR 提升约 0.1–0.4 dB，相对一步修正器的 LPIPS 下降约 0.005–0.015，PSNR 差预计在 ±0.3 dB 内。

## 推翻条件
桥相对原 UNet-L1 的 PSNR 配对均值差 ≤0，或相对一步修正器的 LPIPS 配对均值差 ≥0。达到决策门槛还须通过下述区间判据。

## 相对主干的改动
拟新增 configs/exp/2026-11-29-unet-start-bridge.yaml：只把 F1 路径起点改为初稿 U。四通道 UNet 输入仍为当前状态 x_t 与三张 T2，x_t=U+t(Y−U)+0.5√[t(1−t)]ε，预测 Y 并用 MSE；从 U 开始复用 F1 的 50 步随机采样器。
U 取 UNet-L1@50k 的 last.pt EMA，按 checkpoint 身份、split、1 步及 seed 0 缓存；main_train 生成一次，main_val 复用 f76c92d8003b。训练与推理均按病例、切片 z 对齐，训练时对 U 与配对切片做同步水平翻转。缓存前端冻结；记录 checkpoint SHA256 和两组缓存身份。
准备时报告 train/val 脑区与 GT 病灶的初稿残差 MSE。train 中的初稿为样本内预测，此诊断只描述差异，不据此调阈值或用 val 训练。两条第二阶段共用缓存与配置（各 50k，bs 64，lr 1e-4，EMA 0.9999，seed 0），匹配初始化和数据顺序。

## 评测
同 PIPELINE.md §4。main_val 30 例，last.pt EMA、50 步、seed 0、共享 S_eval；按受试者配对。主比较桥−原 UNet-L1 的 PSNR 双侧 95% bootstrap CI 下界 >0。
生成收益按预设顺序核对桥−一步修正器：LPIPS 双侧 95% CI 上界 <0，PSNR 单侧 95% 下界 >−0.5 dB。Dice、漏检率、假阳性体积报告配对差与 CI；与 F1@50k 比较用于估计起点效应，F0、pix2pix 同表。报告前端训练成本及端到端推理耗时。main_test 冻结。

## 计算和存储预算
cluster，1×A100 80G。共享缓存准备 ≤30 min，300 步 smoke 预算 20 min，正式训练及评测预算 12 h；存储上限 5 GB，另为共享初稿缓存预留 3 GB。病例错配、报错、NaN 或耗时超过该阶段预算 1.5 倍即停并询问；smoke 须通过 U 起点、切片对齐、有限 loss 与小批推理检查，正式训练待单独确认。

## 要保存的产物
result.json（缓存来源、配对与开销）；figures/val_samples.png、figures/train_curve.png；checkpoints/last.pt、best.pt（诊断）；共享初稿与本分支 main_val 推理缓存。

## 结果
【运行后填写】

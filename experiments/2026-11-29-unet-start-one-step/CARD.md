# 2026-11-29-unet-start-one-step

类型：ablation　状态：queued

## 问题
同一个冻结 UNet-L1 初稿 U 和同样的 50k 步预算，一步 MSE 修正能否提高原 UNet-L1 的 PSNR？

## 影响的决定
- 相对原 UNet-L1 的 PSNR 配对差 95% CI 下界 >0：一步方案为候选，若对应多步桥未通过额外收益门槛，优先保留一步方案。
- 未通过：一步修正的优势证据不足；多步方案仅按其自己的预设门槛判断，若两者均未通过则保留原 UNet-L1。

## 预测
- agent：相对原 UNet-L1 的 PSNR 提升约 0.1–0.4 dB。

## 推翻条件
相对原 UNet-L1 的 PSNR 配对均值差 ≤0；优效决策仍需满足区间判据。

## 相对主干的改动
配对卡 experiments/2026-11-29-unet-start-bridge/CARD.md 定义共享初稿缓存及训练设置。拟新增 configs/exp/2026-11-29-unet-start-one-step.yaml：将该卡的多步过程替换为固定 x_t=U、t=0，输入 U 和三张 T2、预测终点 Y，使用同一 MSE；一次前向，沿用相同输出裁剪和第二阶段训练预算。

## 评测
同 PIPELINE.md §4。main_val 30 例、last.pt EMA、1 步、seed 0、共享 S_eval；对原 UNet-L1 作配对比较，主终点 PSNR；报告 LPIPS、Dice、漏检率和假阳性体积。相对多步分支的判据见配对卡。报告含冻结前端的端到端耗时。

## 计算和存储预算
cluster，1×A100 80G，共享配对卡的初稿缓存；300 步 smoke 预算 20 min，正式训练及评测预算 12 h；存储上限 5 GB。病例错配、报错、NaN 或耗时超过该阶段预算 1.5 倍即停并询问；smoke 须通过 U 起点、切片对齐、有限 loss 与小批推理检查，正式训练待单独确认。

## 要保存的产物
result.json；figures/val_samples.png、figures/train_curve.png；checkpoints/last.pt、best.pt（诊断）；main_val 推理缓存。

## 结果
【运行后填写】

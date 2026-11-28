# 2026-11-28-f1-sigma0-ode

类型：ablation　状态：running（2026-11-28 用户批准；纯推理诊断，零重训）

## 问题
不重训模型，仅把已有 F1@50k（`step50k.pt`）的 50 步推理采样从随机 SDE（σ=0.5）改为确定性桥 ODE（σ=0.0），在 main_val 上其假阳性体积和 LPIPS 相对 F1@50k (SDE) 与 F0@50k 怎么变？

## 影响的决定
- 若 `fp_volume` 显著低于 F1@50k (SDE) 且接近/优于 F0@50k（≤1000），同时 LPIPS ≤0.085：说明 F1 输给 F0 主要是采样噪声 σ=0.5 过大；论文拆解起点与采样噪声，并考虑补小 σ 训练。
- 否则（假阳性未明显降近 F0，或去掉 SDE 噪声后 LPIPS >0.090 明显变糊）：说明劣势源于当前桥路径/CSF 反转本身而非纯采样噪声；不再做 σ 扫描，直接进入 H2（病灶加权与分割一致性）。

## 预测
- agent：`step50k.pt` 在 σ=0.5 边缘分布上训练，推理强行置 σ=0 会趋向条件均值，预计 PSNR/SSIM 略升、假阳性体积可能略降，但 LPIPS 变差（变糊），难以同时追平 F0（914 / 0.0737）。
- 用户：（批准时未填写）

## 推翻条件
`F1@50k (σ=0)` 同时满足 `fp_volume ≤ 1000` 且 `LPIPS ≤ 0.080`（既降假阳又不糊），则推翻 agent 预测。

## 相对主干的改动
不修改 `src/` 与 `configs/trunk.yaml`，不重训模型；仅在推理与评测时以 `--set method.sigma=0.0 --set infer.ckpt=step50k` 调用已有 `runs/2026-11-24-trunk-bridge-fm/model/checkpoints/step50k.pt`，写入独立推理缓存键。

## 评测
同 PIPELINE.md §4（main_val 30 例，50 步，seed 0，同一 S_eval=last）。用 `t2flair.compare` 探索性配对比较 `f1_sig0_vs_f1_sde`（对比 `scratch/eval/f1_step50k_result.json`）与 `f1_sig0_vs_f0`（对比 `experiments/2026-11-28-f0-noise-start/result.json`）。

## 计算和存储预算
1×A100 80G（bme_a10080g），仅推理+评测，限时 30 分钟（实际约 6–10 分钟）；存储上限 0.5 GB（仅新增约 75 MB 推理缓存与 result.json）。

## 要保存的产物
result.json；runs/_cache/samples/ 下对应 `sigma=0.0, ckpt=step50k` 的 main_val 推理缓存。

## 结果
待运行。

# 实验登记表

每个实验一行，由 `tools/project.py new` 追加。状态：queued → running → done，另有 stopped（达到停止门槛）和 stale（主干已变，结果不再可比）。一句话结论不超过 40 字，写数字。从旧项目搬来的结论也记在这里，"卡片"一栏写旧项目里的路径。

| id | 类型 | 问题 | 影响的决定 | 状态 | 一句话结论 | 卡片 |
|---|---|---|---|---|---|---|
| 2026-11-24-trunk-bridge-fm | trunk | F1 端到端在 main_val 上的 PSNR 和病灶 Dice | 可信则锁 trunk-v1 并开消融；否则查契约或退回 F0 | done | 80k 19.14 dB / Dice 0.8288，锁 trunk-v1 | [卡片](experiments/2026-11-24-trunk-bridge-fm/CARD.md) |
| 2026-11-26-baseline-unet-l1 | ablation | 同网络同 50k 步的 L1 回归相对 F1@50k 的 PSNR/LPIPS/病灶指标 | 不差于 F1 则论文不能声称生成式收益 | done | PSNR +0.458 dB，LPIPS 差 0.0205，病灶 CI 含 0 | [卡片](experiments/2026-11-26-baseline-unet-l1/CARD.md) |
| 2026-11-26-baseline-pix2pix | ablation | 加对抗项后编造病灶数和 LPIPS 怎么变 | 决定论文是否保留"GAN 编造结构"的论述 | done | 编造 1.567，Holm p≥0.38；LPIPS 差 0.0186 | [卡片](experiments/2026-11-26-baseline-pix2pix/CARD.md) |
| 2026-11-27-baseline-selfrdb | ablation | SelfRDB 相对 F1 及两条基线的病灶与图像指标 | 决定如何报告外部桥模型的病灶 Dice | done | Dice 0.7815，比 F1@50k 低 0.0377（p=7e-5） | [卡片](experiments/2026-11-27-baseline-selfrdb/CARD.md) |
| 2026-11-28-f0-noise-start | ablation | 同网络同 50k 步只把起点换成噪声，F1@50k 相对 F0 的假阳性体积（H1） | H1 成立则保留贡献 2；否则删去，F0 作阴性结果 | done | H1不成立：F1−F0 假阳 +316（p=0.045），F0 LPIPS 0.0737 | [卡片](experiments/2026-11-28-f0-noise-start/CARD.md) |
| 2026-11-28-f1-sigma0-ode | ablation | F1@50k 推理改 σ=0 确定性 ODE 的假阳性体积与 LPIPS | 决定是否补小 σ 训练或直接进 H2 | done | 假阳暴涨至 3685（+2455），LPIPS 0.109，直接进 H2 | [卡片](experiments/2026-11-28-f1-sigma0-ode/CARD.md) |
| 2026-11-28-h2-strain-repa | ablation | F1 加 S_train 表征对齐后漏检率（H2）相对 F1@50k 降多少，假阳性体积是否非劣 | H2 成立则开 UNet-L1 对照；否则改用病灶加权检验 H2 | done | 4372417 未达两项门槛，对齐信号近乎为空，修正版见 2026-11-29-h2-repa-centered | [卡片](experiments/2026-11-28-h2-strain-repa/CARD.md) |
| 2026-11-29-f0-unet-error-complementarity | analysis | F0 的修正方向能否降低 UNet-L1 在脑区及病灶的误差 | 有互补信号则设计残差生成对照，否则回到病灶加权 | done | 病灶 27/30 正向，全脑 +0.00727，通过 | [卡片](experiments/2026-11-29-f0-unet-error-complementarity/CARD.md) |
| 2026-11-29-unet-start-bridge | ablation | 从冻结 UNet-L1 初稿起步的桥能否超过直接回归与同预算一步修正 | PSNR 优效且有额外 LPIPS 收益则复核多步，否则优先一步或原基线 | queued | 共享初稿通过（4374040），待 smoke | [卡片](experiments/2026-11-29-unet-start-bridge/CARD.md) |
| 2026-11-29-unet-start-one-step | ablation | 共享冻结初稿与 50k 步预算，一步 MSE 修正能否改善 PSNR | 优效则作为低开销方案，否则保留原基线并按多步门槛判断 | queued | 共享初稿通过（4374040），待 smoke | [卡片](experiments/2026-11-29-unet-start-one-step/CARD.md) |
| 2026-11-29-h2-repa-centered | ablation | 老师特征中心化后（修第一版缺陷），F1+对齐的漏检率（H2）相对 F1@50k 降多少 | H2 成立则开 UNet-L1 对照；否则对齐路线中止，改病灶加权 | stopped | 4376116 在约 38.6k 步取消，用户决定不续训、不评测；对齐路线中止 | [卡片](experiments/2026-11-29-h2-repa-centered/CARD.md) |
| 2026-11-29-metric-sensitivity | analysis | 已知答案的病灶增减和模糊/噪声下，病灶指标与 PSNR/SSIM 各反应多大，S_eval 能否认出 | 通过则作 C1 主图；S_eval 认不出则停下换评测器 | queued | 待运行 | [卡片](experiments/2026-11-29-metric-sensitivity/CARD.md) |
| 2026-11-29-sharpness-matched | analysis | F1、F0 输出模糊到 UNet-L1 同例清晰度后，UNet-L1 的漏检率和假阳性体积是否仍非劣 | 全部非劣则主线 1 成立、unet-start-bridge 加病灶终点开跑；否则主线 1 降级、先重训抗模糊 S_eval | done | 仅相对 F1 的漏检率通过非劣效（1/4），待核对（4381519） | [卡片](experiments/2026-11-29-sharpness-matched/CARD.md) |
| 2026-11-30-f1-100k | ablation | 同配置 F1 从 80k 续到 100k 能否提高 main_val 配对 PSNR | 配对 CI 下界 >0 则保留 100k 长预算结果，否则停在 80k | done | 4381890，PSNR −0.011 dB，保留 80k | [卡片](experiments/2026-11-30-f1-100k/CARD.md) |
| 2026-11-30-robust-evaluator | ablation | 加画质扰动增强的 S_eval_robust 能否准确、不受画质影响且认出病灶增减；重评后病灶比较是否改变 | 全部通过则按 D-008 作主评测器并重评所有方法；否则保留旧 S_eval，写明偏差 | done | 4382919：A、C过，σ=2未过，保留旧评测器 | [卡片](experiments/2026-11-30-robust-evaluator/CARD.md) |
| 2026-11-30-reader-study | analysis | 非专家盲评：F1 对 F0 的偏好率，生成模型对 UNet-L1 的清晰度差，人工缺失/多出与 S_eval 的一致性 | 偏好率 CI 下界 >0.5 则论文写桥被偏好；否则删去"桥更好看"的说法 | queued | 试用页已生成，待正式导出 | [卡片](experiments/2026-11-30-reader-study/CARD.md) |
| 2026-11-30-evaluator-sensitivity | analysis | 换用 S_eval_robust 后，五组方法比较 × Dice/漏检率/假阳性体积共 15 格的病灶结论是否改变 | 无方向反转且显著性变化 ≤2 则写"结论在两种评测器下一致"；否则写"依赖评测器"、主线 1 弱化 | done | 0 格方向反转，3 格显著性变化，保留原主评测器 | [卡片](experiments/2026-11-30-evaluator-sensitivity/CARD.md) |

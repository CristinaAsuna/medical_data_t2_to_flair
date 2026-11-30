# 当前状态

更新：2026-11-29

## 当前主干

- tag：`trunk-v1`（2026-11-28 锁定，见 D-007）
- commit：`4d0e68d`（F1 正式训练与评测提交；锁定时仓库同步提交见 tag）
- 配置：configs/trunk.yaml（F1 布朗桥 FM，σ=0.5，50k 步作消融基准；主干续训至 80k）
- 评测集：main_val（30 例）；main_test（100 例）冻结（D-003）
- 主指标：F1@80k PSNR 19.135 dB / LPIPS 0.0758 / Dice 0.8288（F1@50k 18.939 dB / 0.0822 / 0.8192；恒等 11.901 dB / 0.4575；真实 FLAIR 参考 Dice 0.8383）
- checkpoint：cluster `runs/2026-11-24-trunk-bridge-fm/model/checkpoints/{last.pt(80k),step50k.pt}`；共享分割器 `runs/2026-11-24-trunk-bridge-fm/{s_train,s_eval}/checkpoints/last.pt`

## 当前唯一问题

老师特征中心化后的 F1+对齐能否降低漏检率并满足假阳性非劣效？→ 卡片：experiments/2026-11-29-h2-repa-centered/CARD.md（running）。

## 排队（最多 5 项）

1. 冻结 UNet-L1 起点的布朗桥：experiments/2026-11-29-unet-start-bridge/CARD.md（queued），与下一项配对。
2. 同预算一步 MSE 修正：experiments/2026-11-29-unet-start-one-step/CARD.md（queued）。
3. 病灶加权（α=5），按修正版 H2 卡片的决定执行。
4. analysis：已知答案测试：experiments/2026-11-29-metric-sensitivity/CARD.md（4379360 已跑完，结果待填；V3 模糊未通过）
5. analysis：清晰度匹配（UNet-L1 病灶持平是否来自评测器偏爱模糊，约 1–1.5 GPU 小时）：experiments/2026-11-29-sharpness-matched/CARD.md（queued，用户 11-29 批准）

数据与环境：BraTS 2021 tar 与 LPIPS AlexNet 权重已在 cluster 共享目录登记（MACHINES.md）；`main` 预处理完成（300/30/100，最大肿瘤裁剪损失 0）；SelfRDB 独立环境在 `cluster:/public_bme2/bme-cuizhm/maxquan/envs/selfrdb`。

## 下一步

- 已生成四项实验的 `tools/project.py audit` 清单，待用户确认后按需清理冗余产物。
- F0 消融（4369469）与 F1 σ=0 诊断（4371904）均已结案。第一版 H2（4372417）已登记结果并标为 `done`，待用户核对。main_test 继续冻结。
- 修正版 H2 作业 4376116（`bme_a10080g`），run_id `2026-11-29-h2-repa-centered-20261129-141248-cluster`，预计启动后约 11–13 小时。Smoke 4375949 通过（1.350 it/s）；完成后在登录节点做 main_val 配对及三项 Holm，卡片结果待用户核对。
- 误差互补分析（4374018）已核对结案为 `done`：病灶 27/30 例正向、全脑 +0.00727，通过预设门槛。
- 冻结 UNet-L1 两分支 CPU 验证通过（4374035）；共享初稿作业 4374040 完成，train 2724adace63d（300 例）、val f76c92d8003b（30 例）。初稿 val/train MSE 全脑 7.87×、病灶 12.06×（scratch/eval/unet-start-anchor-50k-diagnostic.json）；待 GPU smoke 确认。
- 论文实验章节已重排为设置→系统对比→可视化与失败案例→消融，并加结论与五维自审（按 third_party/research-paper-writing）；可视化图由 cluster 作业 4379170 从缓存渲染。

## 搁置的想法

- Full（两种病灶损失都加）；采样步数曲线 {1,2,4,10,50}；文献协议 40 例
- σ 扫描 {0.25, 0.5, 1.0}；小波高频损失；α=10；加大训练例数；5 次采样的不确定性

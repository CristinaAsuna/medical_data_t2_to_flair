# 当前状态

更新：2026-12-01

## 当前主干

- tag：`trunk-v1`（2026-11-28 锁定，见 D-007）
- commit：`4d0e68d`（F1 正式训练与评测提交；锁定时仓库同步提交见 tag）
- 配置：configs/trunk.yaml（F1 布朗桥 FM，σ=0.5，50k 步作消融基准；主干续训至 80k）
- 评测集：main_val（30 例）；main_test（100 例）冻结（D-003）
- 主指标：F1@80k PSNR 19.135 dB / LPIPS 0.0758 / Dice 0.8288（F1@50k 18.939 dB / 0.0822 / 0.8192；恒等 11.901 dB / 0.4575；真实 FLAIR 参考 Dice 0.8383）
- checkpoint：cluster `runs/2026-11-24-trunk-bridge-fm/model/checkpoints/{last.pt(80k),step50k.pt}`；共享分割器 `runs/2026-11-24-trunk-bridge-fm/{s_train,s_eval}/checkpoints/last.pt`

## 当前唯一问题

非专家盲评：桥（F1）是否比噪声起点（F0）更被偏好，生成模型比 UNet-L1 清晰多少，人眼看到的缺失和多出是否与 S_eval 一致？→ 卡片：experiments/2026-11-30-reader-study/CARD.md（queued；试用页 scratch/reader_study/pilot.html 待用户试用）。评测器加固（4382919）已核对数字：A、C 通过，B 的 σ=2 未达标，按 D-008 保留旧 S_eval。

## 排队（最多 5 项）

1. 冻结 UNet-L1 起点的布朗桥：experiments/2026-11-29-unet-start-bridge/CARD.md（queued），与下一项配对。
2. 同预算一步 MSE 修正：experiments/2026-11-29-unet-start-one-step/CARD.md（queued）。
3. 病灶加权（α=5）检验 H2（修正版对齐已停止，对齐路线中止）。
4. analysis：已知答案测试：experiments/2026-11-29-metric-sensitivity/CARD.md（4379360 已跑完，结果待填；V3 模糊未通过）

数据与环境：BraTS 2021 tar 与 LPIPS AlexNet 权重已在 cluster 共享目录登记（MACHINES.md）；`main` 预处理完成（300/30/100，最大肿瘤裁剪损失 0）；SelfRDB 独立环境在 `cluster:/public_bme2/bme-cuizhm/maxquan/envs/selfrdb`。

## 下一步

- 评测器敏感性（4383428）完成，待核对。15 格中 0 格方向反转、3 格显著性变化，达到“依赖评测器”门槛。主评测器按 D-008 仍为旧 S_eval，论文病灶比较注明评测器，见 experiments/2026-11-30-evaluator-sensitivity/CARD.md。
- 2026-11-30 产物清理：全部已结案实验 audit 均无冗余（F0 卡片已写明保留 last.pt）；按用户确认删除 cluster scratch/smoke 下四个旧 smoke 运行（约 4.1G）。修正版 H2 检查点、临时副本和旧清单按用户选择保留。
- F0（4369469）、F1 σ=0（4371904）、第一版 H2（4372417，待用户核对）已结案；修正版 H2（4376116）约 38.6k 步取消，11-30 标为 stopped，检查点保留。main_test 继续冻结。
- 误差互补分析（4374018）结案：病灶 27/30 例正向、全脑 +0.00727，达到门槛。冻结 UNet-L1 两分支 CPU 验证通过（4374035）；共享初稿（4374040）train 2724adace63d（300 例）、val f76c92d8003b（30 例），val/train MSE 全脑 7.87×、病灶 12.06×（scratch/eval/unet-start-anchor-50k-diagnostic.json）。
- 清晰度匹配（4381519）三组各 30/30 例有效，病灶非劣效四项仅通过一项。卡片 `experiments/2026-11-29-sharpness-matched/CARD.md` 已填，待用户核对；按卡片暂缓 unet-start-bridge。
- F1@100k（4381890）已结案，SwanLab 已核对。PSNR 相对 80k −0.011 dB（95% CI [−0.080, +0.054]），保留 80k 长预算参考，见 `experiments/2026-11-30-f1-100k/CARD.md`。
- 论文实验章节已重排为设置→系统对比→可视化与失败案例→消融，并加结论与五维自审（按 third_party/research-paper-writing）；可视化图由 cluster 作业 4379170 从缓存渲染。

## 搁置的想法

- Full（两种病灶损失都加）；采样步数曲线 {1,2,4,10,50}；文献协议 40 例
- σ 扫描 {0.25, 0.5, 1.0}；小波高频损失；α=10；加大训练例数；5 次采样的不确定性

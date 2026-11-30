# 2026-11-30-f1-100k

类型：ablation　状态：queued

## 问题
同配置的 F1 从 80k 续训到 100k，能否提高 30 例 main_val 上的配对平均 PSNR？

## 影响的决定
- PSNR 配对差的 95% CI 下界 >0：保留 F1@100k 作为额外训练预算结果，报告同样本画质与病灶指标的变化。
- 下界 ≤0：以 80k 为长预算参考，这条续训不再增加步数。

## 预测
agent：F1@100k 相对 F1@80k 的完整 main_val PSNR 提高 0.05–0.20 dB。50k→80k 完整评测提高 0.196 dB，而短验证最后 5k 的增量为 0.043 dB。

## 推翻条件
F1@100k − F1@80k 的配对平均 PSNR 差 ≤0，推翻改善方向。

## 相对主干的改动
`configs/exp/2026-11-30-f1-100k.yaml` 只延长训练终点到 100000 步，使用独立 exp 名和 SwanLab 本地日志（`train.swanlab: local`）。复制锁定 F1@80k 的 `last.pt` 到独立运行目录并核对 SHA256，恢复模型、EMA、AdamW、学习率调度器和步数，确认日志 `resumed from step 80000`。训练加载器按现有续训逻辑重新初始化。

## 评测
同 PIPELINE.md §4。对固定终点的 100k `last.pt` 执行 main_val 推理与评测（50 步、seed 0，共用原 S_eval），与主干卡片的 F1@80k `result.json` 用 `compare pair` 逐病例比较，主指标 `psnr:higher`，另报 LPIPS、Dice、漏检率、假阳性体积。与 UNet-L1@50k 的参照属于不同训练预算。main_test 继续冻结。

## 计算和存储预算
1 张 A100 80 GB。预计训练 4.1 小时、推理和评测约 25 分钟，单作业硬上限 6 小时；存储上限 5 GB。续训起点异常、NaN、程序报错或超时即停。

## 要保存的产物
`result.json`（含配对比较）；独立 run 的 `model/log.jsonl`、`model/swanlog/`、`model/checkpoints/{best,last}.pt`；100k 的 main_val 样本缓存。

## 结果
【运行后填写：数字、与主干的差、结论、这个实验不能说明什么】

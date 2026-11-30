# 2026-11-30-robust-evaluator

类型：ablation（评测器）　状态：queued（2026-11-30 用户批准开卡：加固评测器）

## 问题
在只用真实 FLAIR 训练的 S_eval 上加画质扰动增强（模糊、噪声、对比度、低分辨率），得到的 S_eval_robust 能否同时做到：真实 FLAIR 上仍准确、对画质变化不敏感、仍认得出已知的病灶增减？用它重评后，UNet-L1 与 F1、F0 的病灶比较是否改变？

## 影响的决定
- A、B、C 全部通过（见评测）：按 D-008 把 S_eval_robust 定为主病灶评测器，旧 S_eval 作次要并排报告；用它重评全部方法，论文病灶结论以它为准。
- 任一不通过：旧 S_eval 仍为主评测器，论文写明其模糊偏差和本次加固失败；不再继续改评测器，转向人工盲评和论文。

## 预测
- agent：A 真实 FLAIR Dice 0.82–0.84（比旧的低 ≤0.015）；B 通过（σ=2 模糊下漏检率变化 <0.02）；C 通过，球形贴入在新旧评测器上都能被认出（旧 V2 失败主要来自贴入只成功 7/30 例）。重评后 UNet-L1 − F1@50k 的漏检率差比旧评测器高 0.005–0.02（UNet-L1 失去部分模糊红利）。
- 用户：（待填）

## 推翻条件
S_eval_robust 上 r_blur2 或 r_noise010 相对 real_flair 的 |漏检率差| ≥0.02（增强没有消除画质敏感）：agent 的预测被推翻。

## 相对主干的改动
configs/exp/2026-11-30-robust-evaluator.yaml：新增分割器角色 `s_eval_robust`（SegResNet，seed 3，数据、步数、batch、lr、损失同 S_eval，只在 main_train 真实 FLAIR 上训练，从不用于训练生成器），训练时每张切片在脑区内各以 p=0.5 独立做：高斯模糊 σ~U(0,2)、噪声 std~U(0,0.1)、gamma~logU(0.7,1.5)、线性 a~U(0.9,1.1) b~U(−0.1,0.1)；p=0.25 做 1–2 倍降采样再升回，金标准不变（`seg.<role>.augment`，src/t2flair/train_seg.py，默认关闭）。评测用 `eval.segmenter` 选分割器（默认 s_eval）。已知答案改动沿用 2026-11-29-metric-sensitivity 的 r_*，`insert` 换成 `insert_ball`（取下一位受试者最大病灶内最深处为球心、半径 6 体素的一块，按原方式贴入，每例都能贴入）。

## 评测
1. 训练：`python -m t2flair.train_seg --config configs/trunk.yaml --exp configs/exp/2026-11-30-robust-evaluator.yaml --role s_eval_robust`（last.pt，D-006）。
2. 验收（唯一入口，`--references-only`，main_val）：新评测器写 result.json；同一配置加 `--set eval.segmenter=s_eval` 写 scratch/eval/robust_evaluator_old.json。
- A：real_flair Dice 均值 ≥0.82。B：r_blur1、r_blur2、r_noise005、r_noise010 对 real_flair，|漏检率差| <0.02 且 |编造病灶数差| <0.5（点估计）。C：r_erase 漏掉病灶数差、r_insert_ball 编造病灶数差均 >0 且 95% CI 下界 >0（`t2flair.compare pair --a-key perturb_<name> --b-key real_flair`）。
3. 通过后重评（读已有缓存，不生成）：UNet-L1、F0、F1@50k、F1@80k、pix2pix、SelfRDB 各用自己的 --exp 加 `--set eval.segmenter=s_eval_robust`，输出 scratch/eval/robust_<方法>.json。按清晰度匹配卡片同样的规则重做 UNet-L1 对 F1@50k、F0 的病灶非劣效（漏检率 +0.02、假阳性体积 +10%，不做清晰度匹配），比较 --into 本卡 result.json；其余为探索性。main_test 冻结。

## 计算和存储预算
1 张 GPU（bme_gpu）。训练约 1–2 小时，验收约 0.5 小时，重评约 1.5 小时，合计 ≤4 GPU 小时；存储 ≤1 GB（runs/2026-11-24-trunk-bridge-fm/s_eval_robust/）。超过 6 小时、NaN 或报错就停下来问。

## 要保存的产物
result.json（验收和重评的比较）；figures/robustness.png（新旧评测器在各画质扰动下的漏检率和编造病灶数变化）；runs/2026-11-24-trunk-bridge-fm/s_eval_robust/checkpoints/last.pt 和 best.pt。

## 结果
【运行后填写：数字、与主干的差、结论、这个实验不能说明什么】

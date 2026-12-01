# 2026-11-30-evaluator-sensitivity

类型：analysis　状态：queued（2026-11-30 用户批准开卡：用 S_eval_robust 做评测器敏感性分析）

## 问题
把病灶评测器从 S_eval 换成 S_eval_robust（2026-11-30-robust-evaluator，未通过 D-008 验收，只作敏感性分析），五组关键方法比较的病灶结论是否改变？

## 影响的决定
- 15 个格子（见评测）没有方向反转，显著性变化 ≤2 个：论文写"病灶结论在两种评测器下一致"（敏感性分析），主线 1、2 的措辞不变。
- 有任一方向反转，或显著性变化 ≥3 个：论文写"病灶比较依赖评测器"，主线 1 弱化为"在主评测器下"，作为主线 3（评测有隐藏偏差）的证据。
- 无论哪种结果，主评测器仍是旧 S_eval（D-008），本卡的数字只并排报告，不替换主结果。

## 预测
- agent：没有方向反转，显著性变化 ≤2 个；UNet-L1 − F1@50k 的漏检率配对差比旧评测器下增大 0.005–0.02（UNet-L1 失去部分模糊红利）。
- 用户：（待填）

## 推翻条件
任一格方向反转，或 UNet-L1 − F1@50k 的漏检率配对差相对旧评测器的变化 ≤0：agent 的预测被推翻。

## 相对主干的改动
不训练、不生成、不改代码。读六个方法已有的 main_val 推理缓存（seed 0）：UNet-L1@50k（1 步）、F0@50k（50 步）、F1@50k（`infer.ckpt=step50k`，50 步）、F1@80k（主干，50 步）、pix2pix@50k（1 步）、SelfRDB@50k（10 步），各自用原来的 --exp，加 `--set eval.segmenter=s_eval_robust eval.lpips=false`（画质指标与分割器无关，不重算 LPIPS）。旧评测器的数字直接用各方法已有的 result.json（F1@50k 用 paper/data/f1_step50k_main_val.json）。

## 评测
唯一入口，输出：F1@50k 写本卡 result.json，其余写 scratch/eval/sens_{unet,f0,f1_80k,pix2pix,selfrdb}.json。
- 五组比较（A−B）：UNet-L1−F1@50k、UNet-L1−F0、F1@50k−F0、F1@50k−pix2pix、F1@50k−SelfRDB；三个指标：Dice、漏检率、假阳性体积，共 15 格。每格在新、旧评测器下各算一次 `t2flair.compare pair`（配对均值差和 95% bootstrap CI），名称 `new_<A>_vs_<B>`、`old_<A>_vs_<B>`，全部 --into 本卡 result.json。
- 判定：某格 CI 不含 0 记为"显著"。方向反转 = 新旧都显著但符号相反；显著性变化 = 只在一种评测器下显著。
- 探索性：编造病灶数、漏掉病灶数、F1@80k 各比较，恒等和真实 FLAIR 参考在新评测器下的数值。

## 计算和存储预算
1 张 GPU（bme_gpu），6 次评测约 1–1.5 GPU 小时，不新增 runs/ 产物。缺任一缓存就停下汇报，不重新生成；超过 3 小时或报错就停。

## 要保存的产物
result.json（F1@50k 的新评测和 30 组比较）；figures/evaluator_sensitivity.png（15 格新旧配对差与 CI 并排，本地由 result.json 作图）。

## 结果
【运行后填写：数字、与主干的差、结论、这个实验不能说明什么】

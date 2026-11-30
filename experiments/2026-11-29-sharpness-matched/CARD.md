# 2026-11-29-sharpness-matched

类型：analysis　状态：done（待用户核对）

## 问题
把 F1@50k、F0@50k 的输出逐例模糊到与 UNet-L1 同例输出一样清晰后，UNet-L1 的漏检率和假阳性体积是否仍不差于它们？即 UNet-L1 病灶指标不输生成模型，是不是 S_eval 偏爱模糊图造成的（已知答案测试：F1 模糊 σ=1 后漏检率 0.214→0.179，低于 UNet-L1 的 0.205）。

## 影响的决定
- F1、F0 两组都通过病灶非劣效（见评测）：论文主线 1"病灶保真度上回归可替代生成模型"成立，评测器的模糊偏差不能解释它；unet-start-bridge 加病灶非劣效终点后开跑，病灶终点同时按清晰度匹配评。
- 任一项不通过：主线 1 降级（"UNet-L1 的病灶持平部分来自评测器对模糊的偏爱"，若一项更差一项更好则写成"回归在漏检与编造之间取了不同的平衡"）；任何病灶排名结论之前先开卡重训抗模糊的 S_eval（记入 DECISIONS），unet-start-bridge 暂缓。

## 预测
- agent：F1 的匹配 σ 中位数 0.7–1.5 像素；清晰度匹配后 UNet-L1 − F1 的漏检率差 +0.01 到 +0.04（UNet-L1 漏得更多），假阳性体积差 −400 到 −1000 体素（UNet-L1 编得更少），即漏检率非劣效不通过、主线 1 降级为"不同的平衡"；F0 同向。真实 FLAIR 模糊到 UNet-L1 清晰度后漏检率比原图低 >0.02。
- 用户：（待填）

## 推翻条件
清晰度匹配后 UNet-L1 − F1 的漏检率配对均值差 ≤0（匹配后 UNet-L1 漏得不比 F1 多）：agent 的预测被推翻。

## 相对主干的改动
configs/exp/2026-11-29-sharpness-matched.yaml：不训练、不生成新样本，读 F1@50k（`infer.ckpt: step50k`）和 UNet-L1@50k（last.pt，1 步）已有的 main_val 缓存；`eval.sharpness_match.reference` 指向 UNet-L1 的配置。清晰度 S = 脑区（平面内腐蚀 3 像素）平均平面内梯度幅值。每例以 UNet-L1 输出的 S 为目标，二分 σ∈[0,6]，在脑区内做平面内高斯模糊，直到 |S−目标| ≤0.5%；本来就不比目标清晰的输出 σ=0。新增三组：reference（UNet-L1 原输出）、matched（模型输出匹配后）、real_matched（真实 FLAIR 匹配后）。所有组都报告 S 和探索性的平面内拉普拉斯能量。F0、pix2pix 用各自的 --exp 加 `--set eval.sharpness_match.reference=configs/exp/2026-11-26-baseline-unet-l1.yaml`。

## 评测
唯一入口 `python -m t2flair.evaluate --config configs/trunk.yaml --exp configs/exp/2026-11-29-sharpness-matched.yaml --split val --steps 50 --seed 0 --out experiments/2026-11-29-sharpness-matched/result.json`。F0（50 步）、pix2pix（1 步）的同一命令换 --exp、加上述 --set，输出到 scratch/eval/sharpness_matched_{f0,pix2pix}.json。
- 有效性：每次运行 ≥28/30 例匹配成功（|S−目标| ≤0.5% 或 σ=0），否则停下。
- 主比较（A=reference，B=matched，同一文件）：`python -m t2flair.compare pair --a <R> --b <R> --a-key reference --b-key matched --name unet_vs_<f1|f0>_matched --primary miss_rate:lower --noninf miss_rate:lower:0.02 fp_volume:lower:10% --metrics dice fp_lesions missed_lesions psnr lpips sharpness --into experiments/2026-11-29-sharpness-matched/result.json`。
- 通过 = F1、F0 两组的漏检率（单侧 95% 上界 < +0.02）和假阳性体积（上界 < matched 均值的 10%）四项全部非劣；要求全部通过，属于交并检验，不做 Holm。pix2pix、real_matched 对 real_flair、未匹配的比较、拉普拉斯能量都只作探索。

## 计算和存储预算
1 张 GPU（bme_gpu 或任一空闲分区），3 次评测，每次 6 组 × 30 例 S_eval 推理、LPIPS 和二分模糊，合计约 1–1.5 GPU 小时。不新增 runs/ 产物。超过 3 小时或出现 NaN 就停下来问。

## 要保存的产物
result.json（F1 运行和全部 comparisons）；figures/sharpness_matched.png（各方法匹配前后的漏检率对假阳性体积，本地由 result.json 作图）。

## 结果
作业 4381519 正常结束（49 分 35 秒），三组各匹配 30/30 例。σ 中位数（像素）为 F1 0.516、F0 0.609、pix2pix 0.416、真实 FLAIR 0.609。真实 FLAIR 匹配后的漏检率由 0.16755 降至 0.15105（配对差 −0.01650）。
- UNet-L1 − 匹配后 F1：漏检率差 −0.00243，单侧 95% 上界 +0.01489 < +0.02，通过，F1 漏检率差触发推翻条件；假阳性体积差 −112.83 体素，上界 +495.93 > +136.80，未通过。
- UNet-L1 − 匹配后 F0：漏检率差 +0.00971，上界 +0.02500 > +0.02，未通过；假阳性体积差 +185.17 体素，上界 +410.44 > +107.00，未通过。
- 四项仅一项通过，按预设规则降级论文主线 1，暂缓 unet-start-bridge，待抗模糊评测器验证。结论限于 main_val 的 30 例、S_eval 与全脑平均梯度的匹配方式。现有数据无法判定临床病灶优劣或量化模糊偏差对模型差异的因果贡献，病灶局部清晰度也未单独匹配。

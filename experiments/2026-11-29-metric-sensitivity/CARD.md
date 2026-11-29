# 2026-11-29-metric-sensitivity

类型：analysis　状态：queued（2026-11-29 用户批准开卡：已知答案测试）

## 问题
在真实 FLAIR 和 F1@50k 输出上人为抹掉一个病灶、贴入一个病灶、整体模糊或加噪声（答案已知），病灶指标和整图指标（PSNR、SSIM）各自反应多大？S_eval 能否认出病灶的增减？

## 影响的决定
- 有效性通过（见评测 V1–V3）且灵敏度通过（S1、S2）：论文主贡献 C1 的核心证据成立，作为主图；评测器有效性问题算作已回答。
- V1 或 V2 不通过（S_eval 认不出抹掉或贴入的病灶）：评测器不可靠，停下，与用户讨论更换或重训 S_eval（记入 DECISIONS），论文中所有病灶结论降级。
- 只有 V3 不通过（模糊或噪声本身让病灶指标明显变化）：评测器受画质影响，论文写明此混杂；UNet-L1 等偏平滑方法的病灶比较要加注释。

## 预测
- agent：r_erase 使漏掉病灶数上升（CI 不含 0），r_insert 使编造病灶数上升（CI 不含 0）；模糊和噪声下漏检率变化 <0.02、编造病灶数变化 <0.5。在 F1 输出上，抹掉或贴入一个病灶使 PSNR 变化 <0.3 dB、SSIM 变化 <0.01，而 σ=2 模糊使 PSNR 下降 >0.5 dB。
- 用户：（待填）

## 推翻条件
r_erase 的漏掉病灶数差或 r_insert 的编造病灶数差的 95% CI 含 0（S_eval 认不出已知的病灶增减）。

## 相对主干的改动
configs/exp/2026-11-29-metric-sensitivity.yaml：不训练、不生成新样本，不改 exp，读主干 F1@50k（`infer.ckpt: step50k`）已有的 main_val 推理缓存；`eval.perturbations` 列出 12 种改动（src/t2flair/perturb.py）。r_* 改真实 FLAIR，m_* 改 F1@50k 输出；金标准肿瘤掩膜始终不变。erase：抹掉最小的 ≥50 体素病灶（用周围非肿瘤脑组织的中位数加同等起伏的纹理填充，软边缘）；insert：把下一位受试者最小的 50–3000 体素病灶连同强度贴到离肿瘤 ≥10 体素的脑组织里；blur σ=1、2 像素；noise 标准差 0.05、0.1。

## 评测
唯一入口：`python -m t2flair.evaluate --config configs/trunk.yaml --exp configs/exp/2026-11-29-metric-sensitivity.yaml --split val --steps 50 --seed 0 --out experiments/2026-11-29-metric-sensitivity/result.json`。配对比较用 `t2flair.compare pair --a <result> --b <result> --a-key perturb_<name> --b-key <real_flair 或 model>`；real_flair 组没有图像指标，r_* 只比病灶指标。
- V1：r_erase 对 real_flair，漏掉病灶数差 >0 且 95% CI 下界 >0。V2：r_insert 对 real_flair，编造病灶数差 >0 且 CI 下界 >0。
- V3：r_blur2、r_noise010 对 real_flair，|漏检率差| <0.02 且 |编造病灶数差| <0.5（点估计）。
- 灵敏度用归一化响应 R = |配对均值差| / 五个 50k 方法（UNet-L1、F0、F1、pix2pix、SelfRDB）在 main_val 上的极差。极差事先固定：PSNR 2.13 dB、SSIM 0.143、漏掉病灶数 0.10、编造病灶数 3.63、漏检率 0.046、假阳性体积 2290。
- S1：m_erase 的 R(漏掉病灶数) 至少是 R(PSNR) 和 R(SSIM) 的 5 倍；m_insert 的 R(编造病灶数) 至少是 R(PSNR) 和 R(SSIM) 的 5 倍。S2：m_blur2 和 m_noise010 的 R(PSNR) 大于 R(漏检率) 和 R(编造病灶数)。
其余组合（σ=1、噪声 0.05、LPIPS、Dice）为探索性。

## 计算和存储预算
1×A100（或任一有空的 GPU 分区），约 1 GPU 小时（12 组改动 × 30 例的 S_eval 推理和 LPIPS），不新增 runs/ 产物，只写 result.json。超过 3 小时或出现 NaN 就停下来问。

## 要保存的产物
result.json；figures/sensitivity.png（每种改动下各指标的归一化响应 R，本地由 result.json 作图）。

## 结果
【运行后填写：数字、与主干的差、结论、这个实验不能说明什么】

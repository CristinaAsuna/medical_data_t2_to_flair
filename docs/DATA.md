# 数据获取与预处理

## 获取原始数据

使用 BraTS 2021 Task 1 原训练集的 1,251 例胶质瘤多模态 MRI。原始挑战训练集由组织者完成空间配准、去颅骨和 1 mm 各向同性重采样。遵守所用渠道的数据条款，按组织者要求致谢挑战项目和 Synapse ID `syn25829067`。[BraTS 2021 官方数据申请](https://www.med.upenn.edu/cbica/brats2021/) · [TCIA 数据及引用](https://doi.org/10.7937/jc8x-9874) · [BraTS 2021 数据论文](https://arxiv.org/abs/2107.02314)

归档运行使用 Kaggle 上 `dschettler8845/brats-2021-task1` 的 `BraTS2021_Training_Data.tar`，大小 13,396,408,320 字节。通过有权使用的渠道下载。如果从 Kaggle 下载，先在网站完成账户和数据访问设置，再用网页或 Kaggle CLI 获取。不同渠道可能重新打包，下面的归档 SHA-256 对应实际使用的 Kaggle 文件。[实验使用的镜像](https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1)

```bash
# 可选。Kaggle CLI 需要已设置的个人认证。
mkdir -p "$LAB_DATA_DIR/brats2021"
kaggle datasets download -d dschettler8845/brats-2021-task1 \
  -f BraTS2021_Training_Data.tar -p "$LAB_DATA_DIR/brats2021"
```

将外层 ZIP 解开至 `$LAB_DATA_DIR/brats2021`（如下载工具返回 ZIP）。用下面的命令检查并提取项目需要的三个模态文件。

```bash
(
  set -e
  cd "$LAB_DATA_DIR/brats2021"
  printf '%s  %s\n' \
    d0ab6afbafcf54898c52775362c8230261394bb58408d52c054916d68a8b142d \
    BraTS2021_Training_Data.tar | sha256sum --check
  mkdir -p raw
  tar -xf BraTS2021_Training_Data.tar -C raw --wildcards \
    '*_t2.nii.gz' '*_flair.nii.gz' '*_seg.nii.gz'
)
```

从其他获准渠道获取时，将同版 NIfTI 文件整理成下列结构（受试者目录和文件前缀均为原始 BraTS ID）。

```text
$LAB_DATA_DIR/brats2021/raw/
  BraTS2021_00000/
    BraTS2021_00000_t2.nii.gz
    BraTS2021_00000_flair.nii.gz
    BraTS2021_00000_seg.nii.gz
```

## 固定划分与转换

使用 [configs/splits](../configs/splits/) 中的 `main_train.txt`、`main_val.txt`、`main_test.txt`。分别包含 300、30、100 名互斥的受试者。划分内的所有切片跟随同一受试者，发布结果来自 `main_val`，`main_test` 冻结。只需准备这三份列表中的 430 例即可完成预处理。影像与分割器训练使用 `main_train`。

```bash
source tools/env.sh
python -m t2flair.prep --raw "$LAB_DATA_DIR/brats2021/raw" \
  --splits configs/splits/main --protocol main \
  --out "$LAB_DATA_DIR/brats2021/processed/main" --workers 8
```

预处理保持体素轴顺序，最后一轴为轴向切片。T2、FLAIR 独立做逐体积归一化，按各自前景的 99.5 百分位截断，映射到 `[-1, 1]`，背景填 `-1`。脑区为原始 T2 或 FLAIR 的正体素，whole-tumor 掩膜为分割标签大于零。选择脑区占比超过 10% 的切片，然后中心裁剪到 192×192。相邻两张 T2 与当前 T2 构成条件，体积边缘复制最近切片。当前 T2 是 F1 的路径起点，配对的当前 FLAIR 是目标。训练的同步随机水平翻转作用于图像和掩膜。

输出为每个受试者一个 `.npz`，包含 `t2`、`flair`、`brain`、`tumor`、`keep` 和 `z`。核对 `processed/main/manifest.json` 的 `counts` 为 300/30/100，`max_tumor_lost_by_crop < 0.01`。归档数据的最大裁剪病灶损失为 0。环境和完整复现命令见 [运行手册](PIPELINE.md)。

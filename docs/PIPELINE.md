# 复现运行手册

## 环境

在仓库根目录运行。主流程的归档环境为 Linux x86-64、Python 3.12.13、PyTorch 2.6.0（CUDA 12.4），正式训练使用 A100 80 GB。沿用配置中的 batch 和精度可减少训练比较中的额外变量。合成测试可用 CPU。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export LAB_DATA_DIR="$PWD/../t2flair-data"
export LAB_MODELS_DIR="$PWD/../t2flair-models"
export PROJECT_RUNS_ROOT="$PWD/runs/reevaluation"
source tools/env.sh
python -m pip install -r requirements.txt pytest
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest tests -q -rs
```

按[数据说明](DATA.md)准备数据。准备 AlexNet 权重用于 LPIPS，离线评测时把此步骤放在联网机器执行。

```bash
mkdir -p "$TORCH_HOME/hub/checkpoints"
(
  set -e
  cd "$TORCH_HOME/hub/checkpoints"
  curl --fail --location --remote-name https://download.pytorch.org/models/alexnet-owt-7be5be79.pth
  printf '%s  %s\n' 7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02 \
    alexnet-owt-7be5be79.pth | sha256sum --check
)
```

### SelfRDB 专用环境

SelfRDB 的适配使用 Python 3.8、PyTorch 1.13.1、torchvision 0.14.1 和 Lightning 2.2.4。用上游清单创建独立环境，并用 CUDA 11.8 的 `nvcc`、工具包和兼容的 GCC/G++（归档为 7.3.1）编译其自定义算子。下面的 `/opt/cuda-11.8` 应替换为本机安装目录。

```bash
conda env create -f third_party/SelfRDB/requirements.yaml
conda activate selfrdb
export SELFRDB_PYTHON="$(command -v python)"
conda deactivate
source .venv/bin/activate
export CUDA_HOME=/opt/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export CC="$(command -v gcc)" CXX="$(command -v g++)"
export CUDAHOSTCXX="$CXX" MAX_JOBS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_EXTENSIONS_DIR="${TMPDIR:-/tmp}/t2flair-selfrdb-extensions"
```

## 路线 A · 固定权重复评

从 [GitHub Releases](https://github.com/CristinaAsuna/medical_data_t2_to_flair/releases) 下载 `reproduction-v1` 的七个 `.pt` 资产和 `SHA256SUMS` 到同一个目录。Release 说明给出每份权重的训练步数、字节数和来源。安装脚本校验 SHA-256，再将权重放到新建的运行根目录，不需要训练日志。

```bash
bash tools/install-weights.sh /path/to/downloads
for model in f1-50k unet-l1 pix2pix selfrdb f0 sigma0 f1-80k; do
  bash tools/reproduce.sh "$model" "$PROJECT_RUNS_ROOT/results/$model.json"
done
```

| 复评项 | 配置 / 权重 | 推理步骤 |
| --- | --- | --- |
| `f1-50k` | 主配置 / `f1-50k.pt` | 50 步 |
| `unet-l1`、`pix2pix` | 各自差异配置 / 同名资产 | 各 1 次前向 |
| `selfrdb` | SelfRDB 差异配置和上游配置 / `selfrdb.pt` | 10 个扩散时间步，共 20 次生成器前向 |
| `f0` | 噪声起点差异配置 / `f0.pt` | 50 步 |
| `sigma0` | 主配置，推理 σ=0 / 复用 `f1-50k.pt` | 50 步 |
| `f1-80k` | 主配置 / `f1-80k.pt` | 50 步 |

全部使用 `main_val`、推理种子 0 和共享的 `s-eval.pt`。脚本先写缓存，再调用唯一评测入口 `python -m t2flair.evaluate`。以[报告](PROJECT.md)中每行的归档 JSON 为对照，检查 `metrics.model` 的均值和 `n=30`。当前发布整理依据归档结果，未重新运行真实数据评测。使用新建的运行根路径或已知来源的缓存。缓存键含模型名、检查点名、划分、步数、种子和 σ。

## 路线 B · 从头训练

使用 [configs/trunk.yaml](../configs/trunk.yaml) 和 [configs/exp](../configs/exp/) 的差异配置。F1 的条件输入是三张相邻 T2，训练 σ=0.5，50k 步，batch 64，学习率 `1e-4`，EMA 衰减 `0.9999`，种子 0。S_eval 为 SegResNet，使用真实训练集 FLAIR，20k 步，batch 32，学习率 `3e-4`，种子 2。SelfRDB 使用单张 T2、batch 4，适配器负责将 192 裁剪填充到 256 再裁回。

```bash
export PROJECT_RUNS_ROOT="$PWD/runs/retraining"
trunk=2026-11-24-trunk-bridge-fm
python -m t2flair.train_seg --role s_eval
python -m t2flair.train
cp -n "$PROJECT_RUNS_ROOT/$trunk/model/checkpoints/"{last,step50k}.pt
bash tools/reproduce.sh f1-50k "$PROJECT_RUNS_ROOT/results/f1-50k.json"
bash tools/reproduce.sh sigma0 "$PROJECT_RUNS_ROOT/results/sigma0.json"

python -m t2flair.train --set train.steps=80000
cp -n "$PROJECT_RUNS_ROOT/$trunk/model/checkpoints/"{last,step80k}.pt
bash tools/reproduce.sh f1-80k "$PROJECT_RUNS_ROOT/results/f1-80k.json"

for spec in 'unet-l1 2026-11-26-baseline-unet-l1' 'pix2pix 2026-11-26-baseline-pix2pix' 'f0 2026-11-28-f0-noise-start'; do
  read -r name exp <<< "$spec"
  python -m t2flair.train --exp "configs/exp/$exp.yaml"
  cp -n "$PROJECT_RUNS_ROOT/$exp/model/checkpoints/"{last,step50k}.pt
  bash tools/reproduce.sh "$name" "$PROJECT_RUNS_ROOT/results/$name.json"
done

exp=2026-11-27-baseline-selfrdb
"$SELFRDB_PYTHON" "experiments/$exp/train.py" --exp "configs/exp/$exp.yaml"
cp -n "$PROJECT_RUNS_ROOT/$exp/model/checkpoints/"{last,step50k}.pt
bash tools/reproduce.sh selfrdb "$PROJECT_RUNS_ROOT/results/selfrdb.json"
```

第一版病灶表征对齐另需先运行 `python -m t2flair.train_seg --role s_train`，再用 `2026-11-28-h2-strain-repa` 差异配置和 `--set exp=2026-11-28-h2-strain-repa` 从头训练，复制该运行的 `last.pt` 为同目录的 `step50k.pt`，最后以 `h2` 复评。复评前可查看每次训练的 `model/log.jsonl` 末次验证步数来确认 `last.pt` 的训练预算。续训读取同目录的 `last.pt`；重新训练可能因硬件、随机数和数据加载进度产生差异。归档 A100 上 SelfRDB 训练约 7.4 小时，F0 50k 正式作业约 10.8 小时。

## 指标口径

PSNR、SSIM、MAE 在脑区内计算；LPIPS 用 AlexNet 按整张切片计算。固定 S_eval 在合成 FLAIR 和真实 FLAIR 上推理 whole-tumor，再对照标注。假阳性体积统计距标注超过 5 体素的预测，漏检率统计未覆盖的标注比例，连通域阈值见主配置。结果文件还包括恒等 T2 和真实 FLAIR 两个参考项。方法间配对统计可用 `python -m t2flair.compare pair --help` 查看；输入是本次评测生成的两份逐受试者结果。

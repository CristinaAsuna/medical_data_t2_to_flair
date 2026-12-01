#!/usr/bin/env bash
# Run the existing inference and evaluation entry points for one reported result.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source tools/env.sh

profile="${1:?用法：bash tools/reproduce.sh <f1-50k|f1-80k|unet-l1|pix2pix|selfrdb|f0|sigma0|h2> <结果文件>}"
out="${2:?请指定新的结果 JSON 路径}"
if [[ -e "$out" ]]; then
  echo "结果文件已存在，请指定新路径 $out" >&2
  exit 1
fi
config=(--config configs/trunk.yaml)
steps=50
overrides=(infer.ckpt=step50k)
case "$profile" in
  f1-50k) ;;
  f1-80k) overrides[0]=infer.ckpt=step80k ;;
  unet-l1) config+=(--exp configs/exp/2026-11-26-baseline-unet-l1.yaml); steps=1 ;;
  pix2pix) config+=(--exp configs/exp/2026-11-26-baseline-pix2pix.yaml); steps=1 ;;
  selfrdb) config+=(--exp configs/exp/2026-11-27-baseline-selfrdb.yaml); steps=10 ;;
  f0) config+=(--exp configs/exp/2026-11-28-f0-noise-start.yaml) ;;
  sigma0) overrides+=(method.sigma=0.0) ;;
  h2) config+=(--exp configs/exp/2026-11-28-h2-strain-repa.yaml); overrides+=(exp=2026-11-28-h2-strain-repa) ;;
  *) echo "未知复评项 $profile" >&2; exit 2 ;;
esac

args=("${config[@]}" --split val --steps "$steps" --seed 0 --set "${overrides[@]}")
if [[ "$profile" == selfrdb ]]; then
  "${SELFRDB_PYTHON:?请将 SELFRDB_PYTHON 设置为 SelfRDB 环境的 Python 路径}" \
    experiments/2026-11-27-baseline-selfrdb/infer.py --batch 32 "${args[@]}"
else
  "${T2FLAIR_PYTHON:-python}" -m t2flair.infer "${args[@]}"
fi
"${T2FLAIR_PYTHON:-python}" -m t2flair.evaluate --out "$out" "${args[@]}"

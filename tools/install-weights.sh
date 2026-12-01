#!/usr/bin/env bash
# Install verified release assets into an empty run directory.
set -euo pipefail
assets="${1:?用法：bash tools/install-weights.sh <包含 SHA256SUMS 的下载目录>}"
target="${PROJECT_RUNS_ROOT:?请先设置 PROJECT_RUNS_ROOT}"
files=(f1-50k f1-80k unet-l1 pix2pix selfrdb f0 s-eval)
destinations=(
  2026-11-24-trunk-bridge-fm/model/checkpoints/step50k.pt
  2026-11-24-trunk-bridge-fm/model/checkpoints/step80k.pt
  2026-11-26-baseline-unet-l1/model/checkpoints/step50k.pt
  2026-11-26-baseline-pix2pix/model/checkpoints/step50k.pt
  2026-11-27-baseline-selfrdb/model/checkpoints/step50k.pt
  2026-11-28-f0-noise-start/model/checkpoints/step50k.pt
  2026-11-24-trunk-bridge-fm/s_eval/checkpoints/last.pt
)

(
  cd "$assets"
  for name in "${files[@]}"; do
    grep -Eq "^[0-9a-f]{64}  ${name}\\.pt$" SHA256SUMS
  done
  sha256sum --check --strict SHA256SUMS
)
for index in "${!files[@]}"; do
  if [[ ! -f "$assets/${files[$index]}.pt" || -e "$target/${destinations[$index]}" ]]; then
    echo "缺少资产或目标已存在 ${files[$index]}.pt" >&2
    exit 1
  fi
done
for index in "${!files[@]}"; do
  install -D -m 644 "$assets/${files[$index]}.pt" "$target/${destinations[$index]}"
done

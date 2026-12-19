#!/usr/bin/env bash
# Evaluate every saved GRPO checkpoint on the 50-image validation subset and
# print LPIPS/PSNR/SSIM so we can pick the best step.
#
#   bash grpo_sweep.sh [results/grpo_0030000]
set -uo pipefail
cd "$(dirname "$0")"

RUN_DIR=${1:-results/grpo_0030000}
VAL=data/grpo_val
OUT=data/reports/grpo_sweep.txt
mkdir -p data/reports
: > "$OUT"

shopt -s nullglob
for ckpt in "$RUN_DIR"/grpo_model_*.pt; do
  tag=$(basename "$ckpt" .pt)          # grpo_model_000050
  echo "=== $tag  $(date '+%H:%M:%S')" | tee -a "$OUT"
  bash grpo_infer.sh "$ckpt" "${tag}_val" 0 "$VAL" >/dev/null 2>&1 || { echo "infer failed: $tag" | tee -a "$OUT"; continue; }
  python data/tools/eval_metrics.py \
    --pred "preset/output/grpo_${tag}_val" --gt "${VAL}/HR" \
    --metrics lpips,psnr,ssim 2>/dev/null | grep -E 'lpips|psnr|ssim|n:' | tee -a "$OUT"
done
echo "summary -> $OUT"

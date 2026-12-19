#!/usr/bin/env bash
# Confirm the best reward variant on the 200-image test subset with a MATCHED-SEED
# paired baseline (pure base model, same per-image noise as the GDPO inference).
#   bash confirm_test.sh <lora_ckpt> <tag>
set -uo pipefail
PY=/home/feifeng/miniconda3/envs/dsdit/bin/python
CKPT=${1:?need lora ckpt}
TAG=${2:?need tag}
OUT=data/reports/confirm_${TAG}.txt
: > "$OUT"

echo "=== matched-seed base baseline (test200, omega1.2) ===" | tee -a "$OUT"
$PY grpo_gdpo_infer.py --val data/test_subset --output_dir preset/output/base_test_matched --omega 1.2 >/dev/null 2>&1
$PY data/tools/eval_metrics.py --pred preset/output/base_test_matched --gt data/test_subset/HR \
    --metrics lpips,dists,psnr,ssim,musiq 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|musiq|n:' | tee -a "$OUT"

echo "=== $TAG (test200, omega1.2) ===" | tee -a "$OUT"
$PY grpo_gdpo_infer.py --lora_ckpt "$CKPT" --val data/test_subset --output_dir preset/output/${TAG}_test --omega 1.2 >/dev/null 2>&1
$PY data/tools/eval_metrics.py --pred preset/output/${TAG}_test --gt data/test_subset/HR \
    --metrics lpips,dists,psnr,ssim,musiq 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|musiq|n:' | tee -a "$OUT"

for m in lpips dists psnr; do
  echo "=== paired $m : base vs $TAG ===" | tee -a "$OUT"
  $PY paired_analysis.py --pred_a preset/output/base_test_matched --pred_b preset/output/${TAG}_test \
      --gt data/test_subset/HR --metric $m 2>/dev/null | tee -a "$OUT"
done
echo "done -> $OUT"
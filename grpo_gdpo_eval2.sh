#!/usr/bin/env bash
set -uo pipefail
PY=/home/feifeng/miniconda3/envs/dsdit/bin/python
OUT=data/reports/gdpo_eval2.txt
: > "$OUT"
for step in 50 75 125; do
  ckpt=results/gdpo_0030000/gdpo_lora_000${step}.pt
  echo "=== val GDPO step $step ===" | tee -a "$OUT"
  $PY grpo_gdpo_infer.py --lora_ckpt "$ckpt" --val data/grpo_val --output_dir preset/output/gdpo_step${step} --omega 1.2 >/dev/null 2>&1
  $PY data/tools/eval_metrics.py --pred preset/output/gdpo_step${step} --gt data/grpo_val/HR --metrics lpips,dists,psnr,ssim 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|n:' | tee -a "$OUT"
done
echo "=== TEST200 baseline 30k_ag ===" | tee -a "$OUT"
$PY data/tools/eval_metrics.py --pred preset/output/30k_ag --gt data/test_subset/HR --metrics lpips,dists,psnr,ssim 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|n:' | tee -a "$OUT"
echo "=== TEST200 GDPO step100 ===" | tee -a "$OUT"
$PY grpo_gdpo_infer.py --lora_ckpt results/gdpo_0030000/gdpo_lora_000100.pt --val data/test_subset --output_dir preset/output/gdpo_step100_test --omega 1.2 >/dev/null 2>&1
$PY data/tools/eval_metrics.py --pred preset/output/gdpo_step100_test --gt data/test_subset/HR --metrics lpips,dists,psnr,ssim 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|n:' | tee -a "$OUT"
echo "done -> $OUT"

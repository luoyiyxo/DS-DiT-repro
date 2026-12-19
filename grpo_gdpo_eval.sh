#!/usr/bin/env bash
set -uo pipefail
PY=/home/feifeng/miniconda3/envs/dsdit/bin/python
OUT=data/reports/gdpo_eval.txt
: > "$OUT"
echo "=== baseline w1.2 (no LoRA) ===" | tee -a "$OUT"
$PY data/tools/eval_metrics.py --pred data/reports/omega_sweep/images/w1.2 --gt data/grpo_val/HR --metrics lpips,dists,psnr,ssim 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|n:' | tee -a "$OUT"
for step in 50 100 150; do
  ckpt=results/gdpo_0030000/gdpo_lora_000${step}.pt
  echo "=== GDPO step $step ===" | tee -a "$OUT"
  $PY grpo_gdpo_infer.py --lora_ckpt "$ckpt" --val data/grpo_val --output_dir preset/output/gdpo_step${step} --omega 1.2 >/dev/null 2>&1
  $PY data/tools/eval_metrics.py --pred preset/output/gdpo_step${step} --gt data/grpo_val/HR --metrics lpips,dists,psnr,ssim 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|n:' | tee -a "$OUT"
done
echo "done -> $OUT"

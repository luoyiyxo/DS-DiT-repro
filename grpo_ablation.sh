#!/usr/bin/env bash
# Reward ablation for GDPO. All else fixed (G=6, 20-step rollout, lr 1e-4,
# omega 1000, 100 steps, base 30k); only the reward weights change.
set -uo pipefail
PY=/home/feifeng/miniconda3/envs/dsdit/bin/python
OUT=data/reports/ablation.txt
: > "$OUT"

run_variant () {
  local name=$1; shift
  echo "############ variant $name : $* ############" | tee -a "$OUT"
  $PY grpo_gdpo_train.py --steps 100 --group 6 --sample_steps 20 \
      --lr 1e-4 --omega_gdpo 1000 --ckpt_every 25 \
      --out_dir results/ablation_${name} "$@" > results/ablation_${name}.log 2>&1
  echo "--- train tail ---" | tee -a "$OUT"
  grep -E "^step" results/ablation_${name}.log | tail -3 | tee -a "$OUT"
  $PY grpo_gdpo_infer.py --lora_ckpt results/ablation_${name}/gdpo_lora_000100.pt \
      --val data/grpo_val --output_dir preset/output/abl_${name} --omega 1.2 >/dev/null 2>&1
  echo "--- val metrics (step100) ---" | tee -a "$OUT"
  $PY data/tools/eval_metrics.py --pred preset/output/abl_${name} --gt data/grpo_val/HR \
      --metrics lpips,dists,psnr,ssim,musiq 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|musiq|n:' | tee -a "$OUT"
}

# R0 reference (already trained): re-eval its val step100 with musiq for completeness
echo "############ R0 reference (w_lpips=1 w_ssim=0.5) ############" | tee -a "$OUT"
$PY data/tools/eval_metrics.py --pred preset/output/gdpo_step100 --gt data/grpo_val/HR \
    --metrics lpips,dists,psnr,ssim,musiq 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|musiq|n:' | tee -a "$OUT"

run_variant R1_dists   --w_lpips 1.0 --w_ssim 0.5 --w_dists 1.0 --w_musiq 0.0
run_variant R2_musiq   --w_lpips 1.0 --w_ssim 0.5 --w_dists 0.0 --w_musiq 1.0
run_variant R3_percep  --w_lpips 1.0 --w_ssim 0.0 --w_dists 1.0 --w_musiq 1.0

echo "done -> $OUT"
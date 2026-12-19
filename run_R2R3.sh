#!/usr/bin/env bash
set -uo pipefail
PY=/home/feifeng/miniconda3/envs/dsdit/bin/python
OUT=data/reports/ablation_R2R3.txt
: > "$OUT"
run_v () {
  local name=$1; shift
  echo "############ $name : $* ############" | tee -a "$OUT"
  $PY grpo_gdpo_train.py --steps 100 --group 6 --sample_steps 20 --lr 1e-4 --omega_gdpo 1000 \
      --ckpt_every 25 --out_dir results/ablation_${name} "$@" > results/ablation_${name}.log 2>&1
  grep -E "^step" results/ablation_${name}.log | tail -3 | tee -a "$OUT"
  $PY grpo_gdpo_infer.py --lora_ckpt results/ablation_${name}/gdpo_lora_000100.pt \
      --val data/grpo_val --output_dir preset/output/abl_${name} --omega 1.2 >/dev/null 2>&1
  $PY data/tools/eval_metrics.py --pred preset/output/abl_${name} --gt data/grpo_val/HR \
      --metrics lpips,dists,psnr,ssim,musiq 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|musiq|n:' | tee -a "$OUT"
}
run_v R2_musiq  --w_lpips 1.0 --w_ssim 0.5 --w_dists 0.0 --w_musiq 1.0
run_v R3_percep --w_lpips 1.0 --w_ssim 0.0 --w_dists 1.0 --w_musiq 1.0
echo "R2R3 done -> $OUT"

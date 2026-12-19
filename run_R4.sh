#!/usr/bin/env bash
set -uo pipefail
PY=/home/feifeng/miniconda3/envs/dsdit/bin/python
OUT=data/reports/ablation_R4.txt
: > "$OUT"
$PY grpo_gdpo_train.py --steps 100 --group 6 --sample_steps 20 --lr 1e-4 --omega_gdpo 1000 \
    --ckpt_every 25 --w_lpips 1.0 --w_ssim 0.5 --w_dists 0.0 --w_musiq 0.3 \
    --out_dir results/ablation_R4_balance > results/ablation_R4_balance.log 2>&1
grep -E "^step" results/ablation_R4_balance.log | tail -2 | tee -a "$OUT"
$PY grpo_gdpo_infer.py --lora_ckpt results/ablation_R4_balance/gdpo_lora_000100.pt \
    --val data/grpo_val --output_dir preset/output/abl_R4_balance --omega 1.2 >/dev/null 2>&1
$PY data/tools/eval_metrics.py --pred preset/output/abl_R4_balance --gt data/grpo_val/HR \
    --metrics lpips,dists,psnr,ssim,musiq 2>/dev/null | grep -E 'lpips|dists|psnr|ssim|musiq|n:' | tee -a "$OUT"
echo "R4 done"

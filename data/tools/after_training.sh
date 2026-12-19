#!/usr/bin/env bash
# Wait for training to finish, then run inference on the 200-image test subset
# for checkpoints 10k / 20k / 30k (no AG) and 30k (with AG).
#
#   tmux new -s infer
#   bash data/tools/after_training.sh
#
# Safe to start while training is still running: it polls for the final ckpt
# and for enough free GPU memory.
set -uo pipefail
cd "$(dirname "$0")/../.."

EXP=results/000-dsdit/checkpoints
FINAL=$EXP/0030000.pt
LOG=results/after_training.log
mkdir -p results preset/output
exec >> "$LOG" 2>&1

echo "=== $(date '+%F %T') waiting for $FINAL"
while true; do
  if [ -f "$FINAL" ]; then
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${free:-0}" -gt 18000 ]; then
      echo "=== $(date '+%F %T') final ckpt ready, free=${free} MiB, start"
      break
    fi
  fi
  sleep 60
done

run() {  # run <ckpt> <outdir> [extra args...]
  local ckpt="$1" out="$2"; shift 2
  echo "=== $(date '+%F %T') infer $ckpt -> $out $*"
  python infer_sr.py \
    --pretrained_model preset/models/stable-diffusion-3-medium/sd3_medium.safetensors \
    --checkpoint "$ckpt" \
    --lr_dir data/test_subset/LR_x8 \
    --ref_dir data/test_subset/Ref \
    --output_dir "$out" \
    --image_size 512 --steps 40 --sampler euler \
    --device cuda "$@" || echo "!!! FAILED: $ckpt $*"
}

# ---- preflight: 1 image, 3 steps, must produce a PNG ----
mkdir -p data/test_one/LR_x8 data/test_one/Ref data/test_one/HR preset/output/_smoke
name=$(ls data/test_subset/LR_x8 | head -1)
ln -sfn "$(readlink -f "data/test_subset/LR_x8/$name")" "data/test_one/LR_x8/$name"
ln -sfn "$(readlink -f "data/test_subset/Ref/$name")"   "data/test_one/Ref/$name"
ln -sfn "$(readlink -f "data/test_subset/HR/$name")"    "data/test_one/HR/$name"
python infer_sr.py \
  --pretrained_model preset/models/stable-diffusion-3-medium/sd3_medium.safetensors \
  --checkpoint "$EXP/0030000.pt" \
  --lr_dir data/test_one/LR_x8 --ref_dir data/test_one/Ref \
  --output_dir preset/output/_smoke --image_size 512 --steps 3 --sampler euler \
  --device cuda
if [ ! -f "preset/output/_smoke/$name" ]; then
  echo "!!! preflight failed: no output for $name, aborting"
  exit 1
fi
echo "=== $(date '+%F %T') preflight OK ($name)"

run "$EXP/0010000.pt" preset/output/10k_noag
run "$EXP/0020000.pt" preset/output/20k_noag
run "$EXP/0030000.pt" preset/output/30k_noag
run "$EXP/0030000.pt" preset/output/30k_ag --autog --guidance 1.2 --ref_scale_weak 0.0

echo "=== $(date '+%F %T') all done"
ls -1 preset/output/*/ | head -40

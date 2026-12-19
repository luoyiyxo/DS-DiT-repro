#!/usr/bin/env bash
# Overnight training on a single 24 GB GPU. Override any value via env vars, e.g.
#   STEPS=10000 LR=1e-5 bash data/tools/overnight_20k.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

STEPS=${STEPS:-30000}
LR=${LR:-2e-3}
BATCH=${BATCH:-1}
CKPT_EVERY=${CKPT_EVERY:-5000}
IMAGE_SIZE=${IMAGE_SIZE:-512}
WORKERS=${WORKERS:-4}
OPT=${DSDIT_OPT:-adafactor}
GRAD_CKPT=${DSDIT_GRAD_CKPT:-1}
NAME=${NAME:-train_${STEPS}_lr${LR}}
PY=${PY:-python}

mkdir -p results
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export DSDIT_OPT="$OPT"
export DSDIT_GRAD_CKPT="$GRAD_CKPT"

echo "=== $(date '+%F %T') start ==="
echo "steps=$STEPS lr=$LR batch=$BATCH opt=$OPT grad_ckpt=$GRAD_CKPT image=$IMAGE_SIZE"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

"$PY" -m torch.distributed.run --nproc_per_node=1 --standalone \
  data/tools/train_3090.py \
  --pretrained_model preset/models/stable-diffusion-3-medium/sd3_medium.safetensors \
  --hr_dir data/second_processed/train/HR \
  --lr_dir data/second_processed/train/LR_x8 \
  --ref_dir data/second_processed/train/Ref \
  --results_dir results \
  --max_steps "$STEPS" \
  --global_batch_size "$BATCH" \
  --lr "$LR" \
  --weight_decay 0.001 \
  --ckpt_every "$CKPT_EVERY" \
  --log_every 50 \
  --image_size "$IMAGE_SIZE" \
  --num_workers "$WORKERS" \
  2>&1 | tee "results/${NAME}.log"

echo "=== $(date '+%F %T') done ==="

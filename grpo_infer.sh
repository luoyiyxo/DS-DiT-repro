#!/usr/bin/env bash
# Inference with a GRPO checkpoint.
# The network architecture is unchanged, so we reuse the ORIGINAL infer_sr.py;
# only the checkpoint and the output directory (grpo_ prefix) differ.
#
#   bash grpo_infer.sh <ckpt> <tag> [ag=0] [data_dir=data/test_subset]
#
#   ag=0 -> preset/output/grpo_<tag>
#   ag=1 -> preset/output/grpo_<tag>_ag   (--autog --guidance 1.2)
set -euo pipefail
cd "$(dirname "$0")"

CKPT=${1:?usage: grpo_infer.sh <ckpt> <tag> [ag] [data_dir]}
TAG=${2:?}
AG=${3:-0}
DATA=${4:-data/test_subset}

OUT="preset/output/grpo_${TAG}"
EXTRA=()
if [ "$AG" = "1" ]; then
  OUT="${OUT}_ag"
  EXTRA=(--autog --guidance 1.2 --ref_scale_weak 0.0)
fi

mkdir -p preset/output
python infer_sr.py \
  --pretrained_model preset/models/stable-diffusion-3-medium/sd3_medium.safetensors \
  --checkpoint "$CKPT" \
  --lr_dir "${DATA}/LR_x8" \
  --ref_dir "${DATA}/Ref" \
  --output_dir "$OUT" \
  --image_size 512 --steps 40 --sampler euler \
  --device cuda ${EXTRA[@]+"${EXTRA[@]}"}

echo "saved to ${OUT}"

#!/usr/bin/env bash
# Metrics for a GRPO output directory (appends to data/reports/grpo_metrics.txt).
#   bash grpo_eval.sh <pred_dir> [tag] [gt_dir]
set -euo pipefail
cd "$(dirname "$0")"

PRED=${1:?usage: grpo_eval.sh <pred_dir> [tag] [gt_dir]}
TAG=${2:-$(basename "$PRED")}
GT=${3:-data/test_subset/HR}

mkdir -p data/reports
{
  echo "##### ${TAG}  (${PRED} vs ${GT})"
  python data/tools/eval_metrics.py --pred "$PRED" --gt "$GT"
} | tee -a data/reports/grpo_metrics.txt

#!/usr/bin/env bash
# Started by the user in tmux. It waits for GRPO training to finish, then:
#   1) sweeps the saved checkpoints on the 50-image validation set
#   2) picks the best one by LPIPS
#   3) runs 200-image test inference with and without autoguidance
#   4) computes LPIPS / PSNR / SSIM and writes a summary
# It never touches the repo code and leaves markers for the scheduled agent.
#
#   tmux new -s grpoeval
#   bash data/tools/grpo_after_training.sh
#   # Ctrl-b then d
set -uo pipefail
cd "$(dirname "$0")/../.."

RUN=results/grpo_0030000
FINAL=$RUN/grpo_model_000250.pt
LOG=data/reports/grpo_pipeline.log
DONE=data/reports/grpo_pipeline.done
mkdir -p data/reports preset/output
rm -f "$DONE"
exec >> "$LOG" 2>&1

echo "=== $(date '+%F %T') pipeline start (waiting for $FINAL)"

for _ in $(seq 1 600); do
  [ -f "$FINAL" ] && break
  sleep 60
done
if [ ! -f "$FINAL" ]; then echo "FINAL CKPT MISSING"; exit 1; fi
echo "final ckpt found: $FINAL"

for _ in $(seq 1 240); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${free:-0}" -gt 18000 ]; then echo "GPU free: ${free} MiB"; break; fi
  sleep 30
done

echo "=== $(date '+%F %T') sweep on validation set"
bash grpo_sweep.sh "$RUN"

BEST=$(python - <<'PY'
import re
best, tag, besttag = None, None, ""
for line in open("data/reports/grpo_sweep.txt"):
    m = re.match(r"=== (grpo_model_\d+)", line)
    if m:
        tag = m.group(1)
    v = re.search(r"lpips:\s*([0-9.]+)", line)
    if v and tag and (best is None or float(v.group(1)) < best):
        best, besttag = float(v.group(1)), tag
print(besttag)
PY
)
echo "best checkpoint: ${BEST:-NONE}"
[ -n "$BEST" ] || { echo "NO BEST CKPT"; exit 1; }

echo "=== $(date '+%F %T') final 200-image inference"
bash grpo_infer.sh "$RUN/$BEST.pt" best 0
bash grpo_infer.sh "$RUN/$BEST.pt" best 1

echo "=== $(date '+%F %T') metrics"
{
  echo "##### grpo_best  ($BEST, no AG)"
  python data/tools/eval_metrics.py --pred preset/output/grpo_best \
      --gt data/test_subset/HR --metrics lpips,psnr,ssim
  echo "##### grpo_best_ag  ($BEST, AG w=1.2)"
  python data/tools/eval_metrics.py --pred preset/output/grpo_best_ag \
      --gt data/test_subset/HR --metrics lpips,psnr,ssim
} | tee data/reports/grpo_final_metrics.txt

echo "$BEST" > data/reports/grpo_best.txt
date '+%F %T' > "$DONE"
echo "=== $(date '+%F %T') pipeline done"

# GRPO post-training of the DS-DiT PLW gate

Goal: keep **everything** from the baseline reproduction fixed (model, data,
512², sampler, shift, inference protocol, metrics) and only post-train the PLW
gate with GRPO on the **final reconstruction reward**.

- Trainable: `*.weighting.gate.*` — the 3-layer MLP that outputs the per-patch
  fusion weights (63.6 M params). Backbone, PLW `zero_proj`, VAE frozen.
- Policy: `w ~ Dirichlet(kappa * softmax(logits))`, `E[w] = softmax(logits)`,
  so deterministic inference is **unchanged**.
- Reward: `-LPIPS - 0.5 * (1 - SSIM)` against HR.
- Advantage: GRPO group baseline, `G=8`, `kappa=8`, `20` sampling steps.
- Update: two-phase step — rollouts with no graph, then replay with the stored
  `w` and backward **per gate call** (`-A/n_calls * mean_patches log pi`), so
  peak memory stays ~7–8 GB on a 24 GB card.

## Files (all new; original files untouched)

```text
models/grpo_dsdit_sr.py     # dsdit_sr.py + ctx in PLW / block / DSDiT
models/grpo_samplers.py     # samplers.py + grpo_sample_euler(ctx)
models/grpo_gate_policy.py  # GateCtx (sample / replay)
grpo_train.py               # GRPO loop
grpo_infer.sh               # inference with a GRPO ckpt (reuses original infer_sr.py)
grpo_eval.sh                # metrics -> data/reports/grpo_metrics.txt
grpo_sweep.sh               # evaluate every ckpt on the 50-image val subset
data/grpo_val/              # 50 test images disjoint from the 200-image subset
results/grpo_0030000/       # ckpts + train.log
preset/output/grpo_*/       # generated images
```

## Smoke test (3 steps, 2 samples — catches runtime errors in ~2 min)

```bash
python grpo_train.py \
  --ckpt results/001-dsdit/checkpoints/0030000.pt \
  --out_dir results/grpo_smoke \
  --steps 3 --group 2 --sample_steps 4 \
  --kappa 8 --lr 1e-3 --ckpt_every 3 --gate_every 1
```

Expect: `trainable gate tensors: 144 | params: 63.6 M`, finite rewards around
`-0.42`, non-zero `gnorm`, peak ≈ 7–8 GB.

## Full run (500 steps)

```bash
tmux new -s grpo
python grpo_train.py \
  --ckpt results/001-dsdit/checkpoints/0030000.pt \
  --out_dir results/grpo_0030000 \
  --steps 500 --group 8 --sample_steps 20 \
  --kappa 8 --lr 1e-3 --adv_eps 0.01 \
  --ckpt_every 50 --gate_every 10 \
  2>&1 | tee results/grpo_train.log
```

- saves `grpo_gate_*.pt` every 10 steps (~130 MB) and `grpo_model_*.pt` every
  50 steps (~6.1 GB);
- ~2 min/step on the 3090 → **~16 h** for 500 steps.

## Pick the best step (50-image val subset, ~12 min/ckpt)

```bash
bash grpo_sweep.sh results/grpo_0030000
cat data/reports/grpo_sweep.txt
```

## Final comparison on the same 200-image test subset

```bash
# best checkpoint, deterministic inference (must beat 0.2250 LPIPS)
bash grpo_infer.sh results/grpo_0030000/grpo_model_000300.pt step300 0
bash grpo_eval.sh preset/output/grpo_step300

# + autoguidance (baseline: 0.2201 LPIPS)
bash grpo_infer.sh results/grpo_0030000/grpo_model_000300.pt step300 1
bash grpo_eval.sh preset/output/grpo_step300_ag
```

Baseline to compare against (same 200 images, `results/metrics.log`):

| | LPIPS | DISTS | PSNR | SSIM |
|---|---|---|---|---|
| 30k | 0.2250 | 0.1241 | 24.07 | 0.5905 |
| 30k + AG | 0.2201 | 0.1151 | 23.87 | 0.5859 |

## Notes

- `infer_sr.py` is used as-is: the GRPO checkpoint has the same keys, which also
  proves that only the gate changed.
- Same `--seed 0` and same image order as the baseline → per-image paired
  comparison is valid.
- If OOM: `--group 6` or `--sample_steps 16`.
- If `gnorm` explodes or rewards collapse: lower `--lr` to 3e-4.

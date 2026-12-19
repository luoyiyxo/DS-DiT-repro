# DS-DiT — Reproduction & RL Post-Training Extension

Reproduction of **"Learning to Balance: Decoupled Siamese Diffusion Transformer for
Reference-Based Remote Sensing Image Super-Resolution"** (ECCV 2026), extended with
**reinforcement-learning post-training** of the model's Patch-Level Weighting (PLW)
gate and a LoRA-based **GDPO** fine-tuning route.

> Upstream model code and the baseline training/inference pipeline come from the
> original authors: [B1nary-L/DS-DiT](https://github.com/B1nary-L/DS-DiT).
> This repository is a student reproduction + research extension, not the official release.

---

## What lives here

The **baseline** (original paper code, unmodified) reproduces the DS-DiT RefSR model:

| File | Role |
|---|---|
| `train_sr.py` / `run_train.sh` | Baseline training (DDP, SD3 VAE, flow-matching) |
| `infer_sr.py` / `run_infer.sh` | Baseline inference, with optional auto-guidance |
| `dataset_sr.py` | HR / LR_x8 / Ref triplet dataset |
| `models/dsdit_sr.py` | DSDiT backbone + PLW gate |
| `models/samplers.py` | Euler / DPM++ samplers |
| `models/model_wrappers.py` | SD3 VAE, latent format, flow-model sampling |

The **additions** (this work) are all `grpo_*`, the `models/grpo_*.py` /
`models/lora.py` modules, the diagnostic/analysis scripts, and `run_R*.sh`:

| Group | Files | What it does |
|---|---|---|
| **Gate-GRPO** | `grpo_train.py`, `models/grpo_{dsdit_sr,gate_policy,samplers}.py`, `grpo_{infer,eval,sweep,ablation}.sh`, `grpo_README.md` | GRPO post-training of the PLW gate. Policy `w ~ Dirichlet(κ·softmax(logits))`; deterministic inference unchanged. Trains only `*.weighting.gate.*`. |
| **GDPO + LoRA (Route C)** | `grpo_gdpo_train.py`, `grpo_gdpo_infer.py`, `models/lora.py`, `grpo_gdpo_eval*.sh` | GDPO-SR adapted to the multi-step DS-DiT flow model: LoRA on attention is the policy, candidate diversity comes from different initial noises, DPO-style loss on per-pixel velocity MSE. |
| **Reference-aware reward** | `build_preference_data.py`, `data_discrimination_check.py`, `refreward_score_check.py`, `change_aware_diag.py` | Builds a preference dataset auto-labelled with a change-aware quality score `Q = -LPIPS - γ·max(false_transfer, 0)`, and checks whether the reference-aware signal ranks candidates differently from plain LPIPS. |
| **Diagnostics / probes** | `grpo_measure_lever.py`, `grpo_noise_diversity.py`, `grpo_misalign_probe.py`, `grpo_rotate_probe.py`, `grpo_omega_sweep.py`, `grpo_verify_sampler.py`, `paired_analysis.py` | Sanity checks and ablation probes: sampler correctness, gate-vs-LoRA gradient leverage, noise diversity, misalignment sensitivity, guidance-ω sweep, per-image paired metric comparison. |
| **Ablation experiments** | `run_R1.sh`, `run_R2R3.sh`, `run_R4.sh`, `confirm_test.sh` | Reward-mixing ablations (LPIPS / SSIM / DISTS / MUSIQ weightings) over the GDPO route. |
| **Helpers** | `data/tools/` | Metrics evaluation (`eval_metrics.py`), subset/grid builders, GPU probe, training wrappers. |

---

## Environment

```bash
conda create -n dsdit python=3.10 -y
conda activate dsdit
pip install -r requirements.txt   # torch, diffusers, timm, einops, accelerate, ...
```

A CUDA GPU is required. The gate-GRPO run fits ~8 GB peak on a 24 GB card; the
baseline needs a multi-GPU node (the provided scripts use `torchrun --nproc_per_node=4`).

> **Not committed:** datasets, checkpoints, generated images and experiment logs
> (tens of GB) are excluded via `.gitignore`. Only `data/tools/` helper code is tracked.

---

## Reproducing the baseline

1. Place the SD3-VAE and datasets under `preset/` (see `run_*.sh` for expected paths):
   - `preset/models/stable-diffusion-3-medium/sd3_medium.safetensors`
   - `preset/datasets/SECOND/{train,test}/{HR,LR_x8,Ref}`
   - `preset/checkpoints/0080000.pt` (released checkpoint, for inference)
2. Train: `bash run_train.sh`  or  Inference: `bash run_infer.sh`
   (set `autog=1` in `run_infer.sh` to enable auto-guidance).

**Baseline reference numbers** (same 200-image test subset, `seed 0`):

| Model | LPIPS ↓ | DISTS ↓ | PSNR ↑ | SSIM ↑ |
|---|---|---|---|---|
| 30k steps | 0.2250 | 0.1241 | 24.07 | 0.5905 |
| 30k + auto-guidance | **0.2201** | 0.1151 | 23.87 | 0.5859 |

---

## RL post-training

### Gate-GRPO

Fine-tune only the PLW gate on the final reconstruction reward
(`-LPIPS - 0.5·(1-SSIM)`) with a GRPO group baseline (`G=8`, `κ=8`, 20 steps).
Full instructions, smoke test and the step-selection sweep are in
[`grpo_README.md`](grpo_README.md). Quick start:

```bash
# smoke test (3 steps, ~2 min)
python grpo_train.py --ckpt results/001-dsdit/checkpoints/0030000.pt \
  --out_dir results/grpo_smoke --steps 3 --group 2 --sample_steps 4 --kappa 8

# infer + eval a GRPO checkpoint (reuses the unmodified infer_sr.py)
bash grpo_infer.sh results/grpo_0030000/grpo_model_000300.pt step300 0
bash grpo_eval.sh  preset/output/grpo_step300
```

### GDPO + LoRA (Route C)

Because the gate-only policy showed little gradient leverage, Route C moves the
policy into the **weights** (LoRA on attention) and takes diversity from the initial
noise. Train and evaluate:

```bash
python grpo_gdpo_train.py --steps 100 --group 6 --sample_steps 20 --lr 1e-4 --omega_gdpo 1000 \
  --w_lpips 1.0 --w_ssim 0.5 --w_dists 1.0 --out_dir results/ablation_R1_dists
python grpo_gdpo_infer.py --lora_ckpt results/ablation_R1_dists/gdpo_lora_000100.pt \
  --val data/grpo_val --output_dir preset/output/abl_R1_dists --omega 1.2
bash run_R1.sh   # end-to-end reward-mixing ablation (R2/R3 in run_R2R3.sh, R4 in run_R4.sh)
```

---

## Results

Full write-ups live in [`data/reports/`](data/reports) (Chinese):
[`research_report.md`](data/reports/research_report.md) (overall),
[`l1_report.md`](data/reports/l1_report.md) (baseline reproduction),
[`grpo_report.md`](data/reports/grpo_report.md) +
[`grpo_vs_l1.md`](data/reports/grpo_vs_l1.md) (gate-GRPO). Small metric summaries
(ablations R1–R4, sweeps, probes) are the `.txt` files in the same folder.

Headline findings (same 200-image test subset, same seed, paired per image):

| Route | Result |
|---|---|
| Baseline (30k + AG) | LPIPS 0.2201 / PSNR 23.87 / SSIM 0.5859 — within the paper's magnitude (LPIPS 0.220 vs 0.217) on 2.3% of the training budget. |
| **Gate-GRPO** (negative) | LPIPS 0.2250 → **0.2480** (+10.2%): the gate has ~zero local leverage, REINFORCE variance explodes. A clear, mechanism-explained null result. |
| Per-image adaptive ω (negative) | Headroom ≈ 0.002 — no usable signal. |
| **GDPO + LoRA (Route C)** | LPIPS 0.2194 → **0.2143** (−2.3%, p=8e-15, 71.5% win), PSNR **+0.28 dB** (p=1e-108, per-image 100% win), SSIM +0.013, DISTS flat; cost MUSIQ −2.36 (perception–fidelity trade-off). |

Reward-mixing ablations (R1–R4) show a simple fidelity reward is best; NR /
perceptual terms just push the model to the other end of the trade-off.

![GDPO qualitative comparison](data/reports/gdpo_qualitative.png)

---

## Notes

- The GRPO checkpoint shares the original key layout, so `infer_sr.py` runs it
  unchanged — which also proves only the intended module changed.
- Experiments use the same `--seed 0` and image order as the baseline, so per-image
  paired comparisons (`paired_analysis.py`) are valid.
- Findings/logs are written to `data/reports/` (not committed).

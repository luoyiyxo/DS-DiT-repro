"""GDPO-style post-training of DS-DiT with LoRA (Route C, weight training).

Adapts GDPO-SR (Group Direct Preference Optimization) to the multi-step DS-DiT
flow model. Unlike gate-GRPO (REINFORCE on 490k gate decisions, no leverage),
here:
  * the policy is the model WEIGHTS via LoRA on attention (real leverage);
  * diversity comes from G different INITIAL NOISES (measured LPIPS sd ~0.004,
    ~60x the gate-jitter sd), so group-relative advantages carry signal;
  * the loss is GDPO's low-variance DPO form on per-pixel velocity MSE,
    NOT trajectory log-probs.

One training step:
  1. rollout G candidates for one LR/Ref prompt with different x_T (ODE, AG);
  2. reward each (=-LPIPS-0.5(1-SSIM)), group-normalise -> advantage A_i;
  3. for each candidate pick t, form x_t=sigma*eps+(1-sigma)*x0_i, target v=eps-x0_i;
     loss = -log sigmoid(-omega * sum_i A_i * (MSE_theta_i - MSE_ref_i));
     policy = LoRA active, reference = LoRA disabled (shared frozen base);
  4. backward into LoRA only.

Memory: one shared bf16 base (~6.4 GB) + fp32 LoRA + gradient checkpointing.

    python grpo_gdpo_train.py --steps 3 --group 2 --sample_steps 8 --out_dir results/gdpo_smoke
"""
import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from infer_sr import DSDiTSampler, load_vae
from models.dsdit_sr import DSDiT, DualJointBlock
from models.lora import inject_lora, lora_parameters, set_lora_active, lora_state_dict
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler
from grpo_train import ssim_torch

GB = 2 ** 30


def enable_checkpointing():
    orig = DualJointBlock.forward

    def ckpt_forward(self, x, lr, ref, c, ref_scale=1.0):
        return torch.utils.checkpoint.checkpoint(
            orig, self, x, lr, ref, c, ref_scale, use_reentrant=False)

    DualJointBlock.forward = ckpt_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--train_dir", default="data/second_processed/train")
    ap.add_argument("--out_dir", default="results/gdpo_0030000")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--sample_steps", type=int, default=20)
    ap.add_argument("--rollout_omega", type=float, default=1.2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--omega_gdpo", type=float, default=1000.0)
    ap.add_argument("--adv_eps", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt_every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--w_lpips", type=float, default=1.0)
    ap.add_argument("--w_ssim", type=float, default=0.5)
    ap.add_argument("--w_dists", type=float, default=0.0)
    ap.add_argument("--w_musiq", type=float, default=0.0)
    args = ap.parse_args()

    device = "cuda"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = DSDiT(input_size=None, pos_embed_max_size=192, patch_size=2, in_channels=16,
                  depth=24, num_patches=36864, qk_norm=None, rmsnorm=False,
                  device=device, dtype=torch.bfloat16)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    del ck
    torch.cuda.empty_cache()

    replaced = inject_lora(model, rank=args.rank, alpha=args.alpha)
    for p in model.parameters():
        p.requires_grad_(False)
    params = lora_parameters(model)
    for p in params:
        p.requires_grad_(True)
    model.eval()
    enable_checkpointing()
    n_lora = sum(p.numel() for p in params)
    print(f"LoRA modules: {len(replaced)} | trainable params: {n_lora / 1e6:.2f} M")

    vae = load_vae(args.pretrained_model, device)
    fmt = SD3LatentFormat()
    ms = ModelSamplingDiscreteFlow(shift=args.shift)
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min),
                        args.sample_steps, device=device)
    sigmas = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])
    sampler = DSDiTSampler(model, ms, ref_scale=1.0, autog=True,
                           ref_scale_weak=0.0, guidance=args.rollout_omega)

    import pyiqa
    weights = {
        "lpips": "data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth",
        "dists": "data/grpo_weights/DISTS_weights-f5e65c96.pth",
        "musiq": "data/grpo_weights/musiq_koniq_ckpt-e95806b9.pth",
    }
    metrics = {}
    for m, w in (("lpips", args.w_lpips), ("dists", args.w_dists), ("musiq", args.w_musiq)):
        if w:
            metrics[m] = pyiqa.create_metric(m, device=device, pretrained_model_path=weights[m])
    print(f"reward = -{args.w_lpips}*LPIPS -{args.w_ssim}*(1-SSIM) "
          f"-{args.w_dists}*DISTS +{args.w_musiq}*MUSIQ/100 | metrics: {list(metrics)}")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    train = Path(args.train_dir)
    names = sorted(p.name for p in (train / "HR").glob("*.png"))
    if args.limit:
        names = names[: args.limit]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    def load(split, name):
        return tf(Image.open(train / split / name).convert("RGB")).unsqueeze(0).to(device)

    def reward(img01, hr01):
        r = 0.0
        if args.w_lpips:
            r -= args.w_lpips * float(metrics["lpips"](img01, hr01).mean())
        if args.w_ssim:
            r -= args.w_ssim * (1 - float(ssim_torch(img01, hr01)))
        if args.w_dists:
            r -= args.w_dists * float(metrics["dists"](img01, hr01).mean())
        if args.w_musiq:
            r += args.w_musiq * float(metrics["musiq"](img01, hr01).mean()) / 100.0
        return r

    t_start = time.time()
    for step in range(args.steps):
        name = names[(args.seed * 100000 + step) % len(names)]
        hr = load("HR", name)
        lr = load("LR_x8", name)
        ref = load("Ref", name)
        hr01 = (hr + 1) / 2
        with torch.no_grad():
            lr_lat = fmt.process_in(vae.encode(lr)).to(torch.bfloat16)
            ref_lat = fmt.process_in(vae.encode(ref)).to(torch.bfloat16)

        # ---- phase 1: rollout G candidates (policy, no grad) ----
        set_lora_active(model, True)
        x0s, rewards = [], []
        with torch.no_grad():
            for gi in range(args.group):
                g = torch.Generator(device=device).manual_seed(args.seed * 100000 + step * 100 + gi)
                xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)
                x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
                img01 = ((vae.decode(fmt.process_out(x0)).float().clamp(-1, 1)) + 1) / 2
                r = reward(img01, hr01)
                x0s.append(x0.detach())
                rewards.append(r)
        R = torch.tensor(rewards, device=device)
        adv = (R - R.mean()) / (R.std(unbiased=False) + args.adv_eps)
        adv = adv.clamp(-5.0, 5.0)

        # ---- phase 2: GDPO update (LoRA grad) ----
        opt.zero_grad(set_to_none=True)
        S = torch.zeros((), device=device)
        mse_thetas, mse_refs = [], []
        for gi in range(args.group):
            x0 = x0s[gi]
            t = torch.rand(1, device=device) * 0.98 + 0.01
            sigma = ms.sigma(t * 1000)
            eps = torch.randn_like(x0)
            sv = sigma.view(1, 1, 1, 1)
            xt = sv * eps + (1 - sv) * x0
            timestep = ms.timestep(sigma).float()
            target_v = (eps - x0).float()

            set_lora_active(model, True)
            v_theta = model(xt.to(torch.bfloat16), lr_lat, ref_lat, timestep, ref_scale=1.0).float()
            mse_theta = ((target_v - v_theta) ** 2).mean()

            set_lora_active(model, False)
            with torch.no_grad():
                v_ref = model(xt.to(torch.bfloat16), lr_lat, ref_lat, timestep, ref_scale=1.0).float()
                mse_ref = ((target_v - v_ref) ** 2).mean()
            S = S + adv[gi] * (mse_theta - mse_ref)
            mse_thetas.append(float(mse_theta.detach()))
            mse_refs.append(float(mse_ref))

        loss = -F.logsigmoid(-args.omega_gdpo * S)
        # checkpoint recomputation re-runs the policy forward; restore active=True
        # so it matches the original forward (reference forward was no_grad).
        set_lora_active(model, True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()

        if (step + 1) % 1 == 0:
            peak = torch.cuda.max_memory_allocated() / GB
            print(f"step {step + 1:4d}/{args.steps} | r {R.mean():+.4f} (sd {R.std(unbiased=False):.4f}) "
                  f"| adv_sd {adv.std(unbiased=False):.2f} | S {float(S):+.5f} | loss {float(loss):.4f} "
                  f"| dMSE {sum(mse_thetas) / len(mse_thetas) - sum(mse_refs) / len(mse_refs):+.5f} "
                  f"| gnorm {float(gnorm):.3e} | peak {peak:.1f}G | {time.time() - t_start:.0f}s", flush=True)

        if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
            torch.save({"lora": lora_state_dict(model), "args": vars(args), "step": step + 1},
                       out_dir / f"gdpo_lora_{step + 1:06d}.pt")
            print(f"saved {out_dir / f'gdpo_lora_{step + 1:06d}.pt'}", flush=True)

    print(f"done in {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()
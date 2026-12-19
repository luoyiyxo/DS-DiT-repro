"""GRPO post-training of the DS-DiT PLW gate on a single 24 GB GPU.

Only `*.weighting.gate.*` parameters are trainable (63.6 M); the DS-DiT backbone,
the PLW `zero_proj` and the VAE stay frozen. Data, resolution, sampler and shift
match the baseline reproduction exactly.

Two-phase step (memory-safe):

  phase 1  rollout, no grad at all
           G trajectories with the SAME initial noise; at every PLW call
               w ~ Dirichlet(kappa * softmax(logits))
           only w (8 KB) is stored, reward = -LPIPS - 0.5*(1-SSIM) at the end.

  phase 2  replay, gate-only grad
           for each trajectory re-run the same sampling with its stored w;
           every gate call recomputes log pi(w) with the gate input detached
           and immediately backprops  -A_g/n_calls * mean_patches(log pi).
           Peak graph is one call (~10 MB), not the 20-step chain.

Example:
  python grpo_train.py \
    --ckpt results/001-dsdit/checkpoints/0030000.pt \
    --out_dir results/grpo_0030000 \
    --steps 500 --group 8 --sample_steps 20 --kappa 8 --lr 1e-3
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from dataset_sr import SuperResolutionDataset, get_sr_transforms
from models.grpo_dsdit_sr import DSDiT
from models.grpo_gate_policy import GateCtx
from models.grpo_samplers import grpo_sample_euler
from models.model_wrappers import SD3LatentFormat, SDVAE, ModelSamplingDiscreteFlow

GB = 2 ** 30


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def load_vae(pretrained_model: str, device) -> SDVAE:
    vae = SDVAE(dtype=torch.float16, device=device)
    with safe_open(pretrained_model, "pt", device="cpu") as f:
        prefix = "first_stage_model." if any(k.startswith("first_stage_model.") for k in f.keys()) else ""
        for key in f.keys():
            if not key.startswith(prefix) or key.startswith("loss."):
                continue
            obj = vae
            for part in key[len(prefix):].split("."):
                obj = obj[int(part)] if part.isdigit() else getattr(obj, part, None)
                if obj is None:
                    break
            if obj is None:
                continue
            try:
                t = f.get_tensor(key).to(device=device, dtype=torch.float16)
                obj.requires_grad_(False)
                obj.set_(t)
            except Exception:
                pass
    vae.eval()
    return vae


def _gaussian_window(size: int, sigma: float, device, dtype):
    coords = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def ssim_torch(x: torch.Tensor, y: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    """Gaussian-window SSIM for [B,3,H,W] tensors in [0,1]."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    win = _gaussian_window(11, 1.5, x.device, x.dtype)
    win2d = (win[:, None] * win[None, :]).expand(x.shape[1], 1, 11, 11).contiguous()
    pad = 5
    mu_x = F.conv2d(x, win2d, padding=pad, groups=x.shape[1])
    mu_y = F.conv2d(y, win2d, padding=pad, groups=x.shape[1])
    sx = F.conv2d(x * x, win2d, padding=pad, groups=x.shape[1]) - mu_x ** 2
    sy = F.conv2d(y * y, win2d, padding=pad, groups=x.shape[1]) - mu_y ** 2
    sxy = F.conv2d(x * y, win2d, padding=pad, groups=x.shape[1]) - mu_x * mu_y
    smap = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sx + sy + c2) + 1e-8)
    return smap.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="baseline 30k checkpoint")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--train_dir", default="data/second_processed/train")
    ap.add_argument("--out_dir", default="results/grpo_0030000")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--sample_steps", type=int, default=20)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--adv_eps", type=float, default=0.01,
                    help="floor on the group std when normalising rewards")
    ap.add_argument("--ckpt_every", type=int, default=50)
    ap.add_argument("--gate_every", type=int, default=10)
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="cap the number of prompts")
    ap.add_argument("--resume", default="", help="gate-only or full checkpoint to resume from")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "GRPO training needs a GPU"
    device = "cuda"
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log("=" * 78)
    log(f"GRPO gate post-training | {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(json.dumps(vars(args), indent=2))

    # ---------------- model ----------------
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = DSDiT(
        input_size=None, pos_embed_max_size=192, patch_size=2, in_channels=16,
        depth=24, num_patches=36864, qk_norm=None, rmsnorm=False,
        device=device, dtype=torch.bfloat16,
    )
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    del ckpt
    gc.collect()
    model.eval()
    log(f"loaded baseline: {args.ckpt}  allocated={torch.cuda.memory_allocated() / GB:.2f} GiB")

    for p in model.parameters():
        p.requires_grad_(False)

    gate_params = []
    for name, p in model.named_parameters():
        if "weighting.gate." in name:
            p.requires_grad_(True)
            gate_params.append(p)
    n_gate = sum(p.numel() for p in gate_params)
    log(f"trainable gate tensors: {len(gate_params)} | params: {n_gate / 1e6:.2f} M")
    assert n_gate > 0, "no gate parameters matched"

    if args.resume:
        r = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = r.get("model", r)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        log(f"resumed from {args.resume} (missing={len(missing)}, unexpected={len(unexpected)})")
        del r
        gc.collect()

    opt = torch.optim.AdamW(gate_params, lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.95))

    # ---------------- vae / reward ----------------
    vae = load_vae(args.pretrained_model, device)
    latent_format = SD3LatentFormat()

    import pyiqa
    # Prefer the local weight file: avoids any network / cache dependency.
    lpips_kwargs = {}
    local_lpips = Path("data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth")
    if local_lpips.exists():
        lpips_kwargs["pretrained_model_path"] = str(local_lpips)
        log(f"LPIPS weights: {local_lpips} (local, no download)")
    lpips_metric = pyiqa.create_metric("lpips", device=device, **lpips_kwargs)
    log("pyiqa lpips ready")

    def reward(img: torch.Tensor, hr: torch.Tensor):
        a = ((img.clamp(-1, 1) + 1) / 2).float()
        b = ((hr.clamp(-1, 1) + 1) / 2).float()
        lp = lpips_metric(a, b).mean()
        ss = ssim_torch(a, b)
        return -lp - 0.5 * (1.0 - ss), float(lp), float(ss)

    # ---------------- data / schedule ----------------
    ds = SuperResolutionDataset(
        hr_dir=f"{args.train_dir}/HR", lr_dir=f"{args.train_dir}/LR_x8",
        ref_dir=f"{args.train_dir}/Ref",
        transform=get_sr_transforms(args.image_size), image_size=args.image_size,
    )
    g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(ds), generator=g).tolist()
    if args.limit:
        order = order[: args.limit]
    while len(order) < args.steps:
        order = order + order
    order = order[: args.steps]

    ms = ModelSamplingDiscreteFlow(shift=args.shift)
    start = ms.timestep(ms.sigma_max)
    end = ms.timestep(ms.sigma_min)
    ts = torch.linspace(start, end, args.sample_steps, device=device)
    sigmas = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])
    n_calls = (len(sigmas) - 1) * len(model.joint_blocks)
    log(f"rollout: {args.sample_steps} steps | gate calls/traj = {n_calls} | "
        f"sigmas[0]={float(sigmas[0]):.3f} sigmas[-2]={float(sigmas[-2]):.4f}")

    # ---------------- loop ----------------
    latent_size = args.image_size // 8
    t_start = time.time()

    for step in range(args.steps):
        hr, lr, ref = ds[order[step]]
        hr = hr.unsqueeze(0).to(device, non_blocking=True)         # float32 [-1,1]
        lr = lr.unsqueeze(0).to(device, non_blocking=True)
        ref = ref.unsqueeze(0).to(device, non_blocking=True)

        with torch.no_grad():
            lr_lat = latent_format.process_in(vae.encode(lr)).to(torch.bfloat16)
            ref_lat = latent_format.process_in(vae.encode(ref)).to(torch.bfloat16)

        gen = torch.Generator(device=device)
        gen.manual_seed(10007 + args.seed * 100000 + step)
        xT = torch.randn(1, 16, latent_size, latent_size, device=device,
                         dtype=torch.bfloat16, generator=gen)

        torch.cuda.synchronize()
        t0 = time.time()

        # ---- phase 1: rollouts (no graph) ----
        rewards, lps, sss, stores = [], [], [], []
        for _gi in range(args.group):
            ctx = GateCtx(kappa=args.kappa, mode="sample")
            x0 = grpo_sample_euler(model, xT, lr_lat, ref_lat, sigmas, ctx)
            with torch.no_grad():
                img = vae.decode(latent_format.process_out(x0)).float()
            r, lp, ss = reward(img, hr)
            rewards.append(float(r))
            lps.append(lp)
            sss.append(ss)
            stores.append(ctx.weights)

        R = torch.tensor(rewards, device=device)
        adv = (R - R.mean()) / (R.std(unbiased=False) + args.adv_eps)
        adv = adv.clamp(-5.0, 5.0)

        # ---- phase 2: replay + gate-only backward ----
        opt.zero_grad(set_to_none=True)
        for gi in range(args.group):
            ctx = GateCtx(kappa=args.kappa, mode="replay",
                          weights=stores[gi], scale=-float(adv[gi]) / n_calls)
            grpo_sample_euler(model, xT, lr_lat, ref_lat, sigmas, ctx)
        grad_norm = torch.nn.utils.clip_grad_norm_(gate_params, args.clip)
        opt.step()

        torch.cuda.synchronize()
        dt = time.time() - t0
        if (step + 1) % 1 == 0:
            peak = torch.cuda.max_memory_allocated() / GB
            log(f"step {step + 1:4d}/{args.steps} | r {R.mean().item():+.5f} "
                f"(sd {R.std(unbiased=False).item():.5f}) | lpips {sum(lps) / len(lps):.4f} "
                f"ssim {sum(sss) / len(sss):.4f} | adv_sd {adv.std(unbiased=False).item():.3f} "
                f"| gnorm {float(grad_norm):.3e} | peak {peak:.1f}G | {dt:.1f}s")

        if (step + 1) % args.gate_every == 0:
            sd = {k: v for k, v in model.state_dict().items() if ".weighting.gate." in k}
            torch.save({"model": sd, "args": vars(args), "step": step + 1},
                       out_dir / f"grpo_gate_{step + 1:06d}.pt")
        if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.steps:
            torch.save({"model": model.state_dict(), "args": vars(args), "step": step + 1},
                       out_dir / f"grpo_model_{step + 1:06d}.pt")
            log(f"saved {out_dir / f'grpo_model_{step + 1:06d}.pt'}")

    log(f"done in {(time.time() - t_start) / 3600:.2f} h")


if __name__ == "__main__":
    main()

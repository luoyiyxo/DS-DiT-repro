"""Measure initial-noise diversity for GDPO viability.

GDPO needs meaningful quality spread WITHIN a group of samples generated for the
same LR/Ref prompt. Here the only stochasticity is the initial noise x_T (the
gate is deterministic). If different x_T give nearly identical outputs, the
group-relative advantage is noise and GDPO cannot learn -- the same failure mode
as gate-GRPO.

For N val images, draw G different initial noises, sample with the baseline
protocol (40-step Euler, shift 3.0, AG omega=1.2), and report reward / LPIPS
mean and std within each group.

    python grpo_noise_diversity.py --images 5 --group 8
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from infer_sr import DSDiTSampler, load_vae
from models.dsdit_sr import DSDiT
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler
from grpo_train import ssim_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--val", default="data/grpo_val")
    ap.add_argument("--images", type=int, default=5)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--omega", type=float, default=1.2)
    ap.add_argument("--out", default="data/reports/noise_diversity.txt")
    args = ap.parse_args()

    device = "cuda"
    torch.set_grad_enabled(False)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = DSDiT(input_size=None, pos_embed_max_size=192, patch_size=2, in_channels=16,
                  depth=24, num_patches=36864, qk_norm=None, rmsnorm=False,
                  device=device, dtype=torch.bfloat16)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model.eval()
    del ck
    torch.cuda.empty_cache()

    vae = load_vae(args.pretrained_model, device)
    fmt = SD3LatentFormat()
    ms = ModelSamplingDiscreteFlow(shift=args.shift)
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min),
                        args.steps, device=device)
    sigmas = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])

    import pyiqa
    lpips = pyiqa.create_metric("lpips", device=device,
                                pretrained_model_path="data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    sampler = DSDiTSampler(model, ms, ref_scale=1.0, autog=True,
                           ref_scale_weak=0.0, guidance=args.omega)

    names = sorted(p.name for p in (Path(args.val) / "HR").glob("*.png"))[: args.images]
    lines = []
    all_sd_lp, all_sd_r = [], []
    t0 = time.time()
    for name in names:
        hr = tf(Image.open(Path(args.val) / "HR" / name).convert("RGB")).unsqueeze(0).to(device)
        lr = tf(Image.open(Path(args.val) / "LR_x8" / name).convert("RGB")).unsqueeze(0).to(device)
        ref = tf(Image.open(Path(args.val) / "Ref" / name).convert("RGB")).unsqueeze(0).to(device)
        hr01 = (hr + 1) / 2
        lr_lat = fmt.process_in(vae.encode(lr))
        ref_lat = fmt.process_in(vae.encode(ref))

        lps, rs = [], []
        for gi in range(args.group):
            g = torch.Generator(device=device).manual_seed(1000 + gi)
            xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)
            x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
            img = vae.decode(fmt.process_out(x0)).float().clamp(-1, 1)
            img01 = (img + 1) / 2
            lp = float(lpips(img01, hr01).mean())
            ss = float(ssim_torch(img01, hr01))
            r = -lp - 0.5 * (1 - ss)
            lps.append(lp)
            rs.append(r)
        sd_lp = float(np.std(lps))
        sd_r = float(np.std(rs))
        all_sd_lp.append(sd_lp)
        all_sd_r.append(sd_r)
        line = (f"{name} | LPIPS mean {np.mean(lps):.4f} sd {sd_lp:.5f} "
                f"(min {min(lps):.4f} max {max(lps):.4f}) | reward sd {sd_r:.5f}")
        print(line)
        lines.append(line)

    summary = (f"\nmean within-group LPIPS sd = {np.mean(all_sd_lp):.5f} | "
               f"reward sd = {np.mean(all_sd_r):.5f}\n"
               f"  > 0.005 LPIPS sd -> GDPO has signal (ODE noise diversity sufficient)\n"
               f"  0.001-0.005 -> weak; consider SDE sampling for more diversity\n"
               f"  < 0.001 -> near-deterministic; ODE GDPO will fail, need SDE")
    print(summary)
    lines.append(summary)
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"saved -> {args.out} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
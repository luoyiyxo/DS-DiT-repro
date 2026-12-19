"""Probe DS-DiT's sensitivity to reference misalignment.

DS-DiT's PLW assumes LR/Ref are spatially aligned. If a small translation of the
reference causes a large LPIPS degradation, there is real headroom for a
misalignment-robust method (the paper's own stated limitation).

For N val images, translate the Ref by delta pixels (reflect fill), run the base
model (AG omega=1.2), and report LPIPS vs HR as a function of delta.

    python grpo_misalign_probe.py --images 10
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from infer_sr import DSDiTSampler, load_vae
from models.dsdit_sr import DSDiT
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler


def translate(x, dx, dy):
    p = max(abs(dx), abs(dy), 1)
    xp = F.pad(x, (p, p, p, p), mode="reflect")
    H, W = x.shape[-2:]
    y0, x0 = p - dy, p - dx
    return xp[..., y0:y0 + H, x0:x0 + W]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--val", default="data/grpo_val")
    ap.add_argument("--images", type=int, default=10)
    ap.add_argument("--deltas", default="0,4,8,16,32")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--omega", type=float, default=1.2)
    ap.add_argument("--out", default="data/reports/misalign_probe.txt")
    args = ap.parse_args()

    device = "cuda"
    torch.set_grad_enabled(False)
    deltas = [int(x) for x in args.deltas.split(",")]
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
    ms = ModelSamplingDiscreteFlow(shift=3.0)
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min),
                        args.steps, device=device)
    sigmas = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])
    sampler = DSDiTSampler(model, ms, ref_scale=1.0, autog=True,
                           ref_scale_weak=0.0, guidance=args.omega)

    import pyiqa
    lpips = pyiqa.create_metric("lpips", device=device,
                                pretrained_model_path="data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth")
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    names = sorted(p.name for p in (Path(args.val) / "HR").glob("*.png"))[: args.images]

    per_delta = {d: [] for d in deltas}
    t0 = time.time()
    for i, name in enumerate(names, 1):
        hr = tf(Image.open(Path(args.val) / "HR" / name).convert("RGB")).unsqueeze(0).to(device)
        lr = tf(Image.open(Path(args.val) / "LR_x8" / name).convert("RGB")).unsqueeze(0).to(device)
        ref = tf(Image.open(Path(args.val) / "Ref" / name).convert("RGB")).unsqueeze(0).to(device)
        hr01 = (hr + 1) / 2
        lr_lat = fmt.process_in(vae.encode(lr))
        row = []
        for d in deltas:
            ref_d = translate(ref, d, d) if d else ref
            ref_lat = fmt.process_in(vae.encode(ref_d))
            g = torch.Generator(device=device).manual_seed(i - 1)
            xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)
            x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
            img01 = ((vae.decode(fmt.process_out(x0)).float().clamp(-1, 1)) + 1) / 2
            lp = float(lpips(img01, hr01).mean())
            per_delta[d].append(lp)
            row.append(f"d{d}:{lp:.4f}")
        print(f"[{i}/{len(names)}] {name} | " + " ".join(row) + f" | {time.time()-t0:.0f}s", flush=True)

    lines = [f"# Misalignment probe ({len(names)} val images, AG omega={args.omega})"]
    base = np.mean(per_delta[deltas[0]])
    lines.append(f"{'delta(px)':>10} {'meanLPIPS':>10} {'vs aligned':>12}")
    for d in deltas:
        m = np.mean(per_delta[d])
        lines.append(f"{d:>10} {m:>10.4f} {100*(m-base)/base:>+11.1f}%")
    report = "\n".join(lines)
    print("\n" + report)
    Path(args.out).write_text(report + "\n")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
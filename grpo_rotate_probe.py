"""Probe DS-DiT sensitivity to reference ROTATION (and scale).

Translation was mild (+5.9% at 32px); rotation breaks patch-level spatial
correspondence more fundamentally. Uses scipy reflect-mode rotation to avoid
border artifacts. If rotation degrades LPIPS sharply, misalignment-robust RefSR
still has headroom.

    python grpo_rotate_probe.py --images 10
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import rotate as ndrotate
from torchvision import transforms

from infer_sr import DSDiTSampler, load_vae
from models.dsdit_sr import DSDiT
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--val", default="data/grpo_val")
    ap.add_argument("--images", type=int, default=10)
    ap.add_argument("--angles", default="0,5,10,20,45")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--omega", type=float, default=1.2)
    ap.add_argument("--out", default="data/reports/rotate_probe.txt")
    args = ap.parse_args()

    device = "cuda"
    torch.set_grad_enabled(False)
    angles = [float(x) for x in args.angles.split(",")]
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

    per_ang = {a: [] for a in angles}
    t0 = time.time()
    for i, name in enumerate(names, 1):
        hr = tf(Image.open(Path(args.val) / "HR" / name).convert("RGB")).unsqueeze(0).to(device)
        lr = tf(Image.open(Path(args.val) / "LR_x8" / name).convert("RGB")).unsqueeze(0).to(device)
        ref_pil = Image.open(Path(args.val) / "Ref" / name).convert("RGB")
        ref_np = np.asarray(ref_pil, np.float32) / 255.0
        hr01 = (hr + 1) / 2
        lr_lat = fmt.process_in(vae.encode(lr))
        row = []
        for a in angles:
            rn = ndrotate(ref_np, a, reshape=False, mode="reflect", order=1) if a else ref_np
            rt = torch.from_numpy(rn).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
            ref_lat = fmt.process_in(vae.encode(rt))
            g = torch.Generator(device=device).manual_seed(i - 1)
            xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)
            x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
            img01 = ((vae.decode(fmt.process_out(x0)).float().clamp(-1, 1)) + 1) / 2
            lp = float(lpips(img01, hr01).mean())
            per_ang[a].append(lp)
            row.append(f"a{a:g}:{lp:.4f}")
        print(f"[{i}/{len(names)}] {name} | " + " ".join(row) + f" | {time.time()-t0:.0f}s", flush=True)

    lines = [f"# Rotation probe ({len(names)} val images, AG omega={args.omega})"]
    base = np.mean(per_ang[angles[0]])
    lines.append(f"{'angle(deg)':>10} {'meanLPIPS':>10} {'vs aligned':>12}")
    for a in angles:
        m = np.mean(per_ang[a])
        lines.append(f"{a:>10g} {m:>10.4f} {100*(m-base)/base:>+11.1f}%")
    report = "\n".join(lines)
    print("\n" + report)
    Path(args.out).write_text(report + "\n")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
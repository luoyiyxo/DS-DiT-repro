"""Omega oracle sweep: is per-image adaptive autoguidance worth learning?

For each validation image, run the baseline 30k model at several guidance
coefficients omega (autoguidance ON, ref_scale_weak=0), score every output
against HR, and compare:

  fixed omega=1.2 (the paper's setting)  vs  per-image oracle best omega.

The oracle cheats (it picks omega using HR), so it is an UPPER BOUND on what
any learned per-image omega predictor could achieve. If the oracle gain is
~0, fixed omega is already near-optimal and there is nothing to learn.

Protocol is identical to the baseline reproduction: original DSDiT + sample_euler,
40 steps, shift 3.0, ref_scale 1.0, ref_scale_weak 0. Each image uses ONE fixed
initial noise shared across all omega (paired comparison, removes noise variance).

    python grpo_omega_sweep.py --limit 50
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchvision.utils import save_image

from infer_sr import DSDiTSampler, load_image, load_vae
from models.dsdit_sr import DSDiT
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler

WEIGHTS = {
    "lpips": "data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth",
    "dists": "data/grpo_weights/DISTS_weights-f5e65c96.pth",
    "musiq": "data/grpo_weights/musiq_ava_ckpt-e8d3f067.pth",
}
# metrics where lower is better
LOWER = {"lpips", "dists", "psnr_err"}


def build_metrics(device):
    import pyiqa
    fns = {}
    for m, path in WEIGHTS.items():
        try:
            kw = {"pretrained_model_path": path} if Path(path).exists() else {}
            fns[m] = pyiqa.create_metric(m, device=device, **kw)
            print(f"  loaded metric: {m}")
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] {m} local weights failed ({e}); retrying default download")
            try:
                fns[m] = pyiqa.create_metric(m, device=device)
                print(f"  loaded metric: {m} (default weights)")
            except Exception as e2:  # noqa: BLE001
                print(f"  [skip] {m} unavailable ({e2})")
    return fns


def score(img01, hr_np, fns, device):
    """img01: [1,3,H,W] in [0,1]; hr_np: HxWx3 float32 in [0,1]."""
    out = {}
    hr_t = torch.from_numpy(hr_np).permute(2, 0, 1).unsqueeze(0).to(device)
    for m, fn in fns.items():
        out[m] = float(fn(img01, hr_t).mean())
    pred_np = img01[0].permute(1, 2, 0).cpu().numpy()
    out["psnr"] = float(peak_signal_noise_ratio(hr_np, pred_np, data_range=1.0))
    out["ssim"] = float(structural_similarity(hr_np, pred_np, channel_axis=2, data_range=1.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--val", default="data/grpo_val")
    ap.add_argument("--omegas", default="1.0,1.1,1.2,1.3,1.4")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="data/reports/omega_sweep")
    ap.add_argument("--save_images", action="store_true")
    args = ap.parse_args()

    device = "cuda"
    torch.set_grad_enabled(False)
    omegas = [float(x) for x in args.omegas.split(",")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model...")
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

    fns = build_metrics(device)

    val = Path(args.val)
    names = sorted(p.name for p in (val / "HR").glob("*.png"))
    if args.limit:
        names = names[: args.limit]
    print(f"{len(names)} images x {len(omegas)} omegas = {len(names) * len(omegas)} rollouts")

    records = []
    t_start = time.time()
    for idx, name in enumerate(names):
        hr = load_image(val / "HR" / name, 512).to(device)
        lr = load_image(val / "LR_x8" / name, 512).to(device)
        ref = load_image(val / "Ref" / name, 512).to(device)
        hr_np = ((hr[0].permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1)
        lr_lat = fmt.process_in(vae.encode(lr))
        ref_lat = fmt.process_in(vae.encode(ref))

        # one fixed noise per image, shared across all omega
        g = torch.Generator(device=device).manual_seed(args.seed * 100000 + idx)
        xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)

        per_omega = {}
        for w in omegas:
            sampler = DSDiTSampler(model, ms, ref_scale=1.0, autog=True,
                                   ref_scale_weak=0.0, guidance=w)
            x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
            img = vae.decode(fmt.process_out(x0)).float().clamp(-1, 1)
            img01 = (img + 1) / 2
            per_omega[w] = score(img01, hr_np, fns, device)
            if args.save_images:
                d = out_dir / "images" / f"w{w:g}"
                d.mkdir(parents=True, exist_ok=True)
                save_image(img, d / name, normalize=True, value_range=(-1, 1))
        records.append({"name": name, "scores": per_omega})

        best_lp = min(omegas, key=lambda w: per_omega[w]["lpips"])
        mu = (lambda w: f"/mu{per_omega[w]['musiq']:.1f}") if "musiq" in fns else (lambda w: "")
        print(f"[{idx + 1}/{len(names)}] {name} | "
              + " ".join(f"w{w:g}:lp{per_omega[w]['lpips']:.4f}{mu(w)}" for w in omegas)
              + f" | best_lp w{best_lp:g} | {time.time() - t_start:.0f}s")

    # ---------------- aggregate ----------------
    metrics = [m for m in ("lpips", "dists", "musiq") if m in fns] + ["psnr", "ssim"]
    fixed = {w: {m: float(np.mean([r["scores"][w][m] for r in records])) for m in metrics}
             for w in omegas}

    def oracle(m):
        lower = m in ("lpips", "dists")
        picks, vals = [], []
        for r in records:
            bw = (min if lower else max)(omegas, key=lambda w: r["scores"][w][m])
            picks.append(bw)
            vals.append(r["scores"][bw][m])
        hist = {w: picks.count(w) for w in omegas}
        return float(np.mean(vals)), hist

    lines = []
    lines.append(f"# Omega oracle sweep  ({len(records)} val images, {args.steps} steps, "
                 f"shift {args.shift}, paired noise)")
    lines.append(f"ckpt: {args.ckpt}\n")
    lines.append("## Fixed-omega means")
    lines.append(f"{'omega':>6} " + " ".join(f"{m:>8}" for m in metrics))
    for w in omegas:
        lines.append(f"{w:>6g} " + " ".join(f"{fixed[w][m]:>8.4f}" for m in metrics))

    lines.append("\n## Oracle (per-image best) vs fixed 1.2")
    base = fixed.get(1.2, fixed[omegas[len(omegas) // 2]])
    for m in metrics:
        ov, hist = oracle(m)
        lower = m in ("lpips", "dists")
        gain = (base[m] - ov) if lower else (ov - base[m])
        lines.append(f"{m:>8}: fixed1.2 {base[m]:.4f} | oracle {ov:.4f} | "
                     f"gain {gain:+.4f} | best-omega hist {hist}")

    report = "\n".join(lines)
    print("\n" + report)
    (out_dir / "report.txt").write_text(report + "\n")
    (out_dir / "records.json").write_text(json.dumps(
        {"args": vars(args), "fixed": fixed, "records": records}, indent=2))
    print(f"\nsaved -> {out_dir / 'report.txt'} and records.json")
    print(f"total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
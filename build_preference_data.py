"""Build a RS RefSR preference dataset for a reference-aware reward model.

For each source (LR, Ref, HR + change mask) generate a candidate spectrum that
includes BOTH good methods and explicit error modes (blind reference copy,
misaligned reference, low-level degradation), then auto-label quality with a
reference-aware criterion:

    Q = -LPIPS(out, HR) - gamma * max(ft_C, 0)
    ft_C = MSE_HR_C - MSE_Ref_C   (positive => false transfer in changed regions)

Higher Q = better. LPIPS gives perceptual fidelity (MSE alone is fooled by blur);
the false-transfer term is the reference-aware signal that FR metrics under-weight. Candidates are saved as PNGs and a manifest.json
records scores + pairwise preferences.

    python build_preference_data.py --limit 20
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, rotate as ndrotate
from torchvision import transforms

from infer_sr import DSDiTSampler, load_vae
from models.dsdit_sr import DSDiT
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler

DSDIT = Path("/home/feifeng/paper_repro/DS-DiT")
LAB = DSDIT / "data/second_dataset/SECOND_total_test/test"


def translate(x, dx, dy):
    p = max(abs(dx), abs(dy), 1)
    xp = torch.nn.functional.pad(x, (p, p, p, p), mode="reflect")
    H, W = x.shape[-2:]
    return xp[..., p - dy:p - dy + H, p - dx:p - dx + W]


def to_pil(a01):
    return Image.fromarray((np.clip(a01, 0, 1) * 255).astype(np.uint8))


def load01(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def mse_region(a, b, mask):
    d = ((a - b) ** 2).mean(axis=2)
    return float(d[mask].mean()) if mask.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DSDIT / "results/001-dsdit/checkpoints/0030000.pt"))
    ap.add_argument("--pretrained_model",
                    default=str(DSDIT / "preset/models/stable-diffusion-3-medium/sd3_medium.safetensors"))
    ap.add_argument("--src", default=str(DSDIT / "data/grpo_val"))
    ap.add_argument("--out", default=str(DSDIT / "data/preference_dataset"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--omegas", default="1.0,1.2,1.4,1.8")
    args = ap.parse_args()

    device = "cuda"
    torch.set_grad_enabled(False)
    out = Path(args.out)
    cand_root = out / "candidates"
    cand_root.mkdir(parents=True, exist_ok=True)
    omegas = [float(x) for x in args.omegas.split(",")]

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
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min), args.steps, device=device)
    sigmas = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])

    import pyiqa
    lpips = pyiqa.create_metric("lpips", device=device,
                                pretrained_model_path=str(DSDIT / "data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth"))

    def to_t(a):
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device)

    def dsdit(lr_t, ref_t, omega, seed):
        lr_lat = fmt.process_in(vae.encode(lr_t))
        ref_lat = fmt.process_in(vae.encode(ref_t))
        sampler = DSDiTSampler(model, ms, ref_scale=1.0, autog=True, ref_scale_weak=0.0, guidance=omega)
        g = torch.Generator(device=device).manual_seed(seed)
        xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)
        x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
        return ((vae.decode(fmt.process_out(x0)).float().clamp(-1, 1))[0].permute(1, 2, 0).cpu().numpy() + 1) / 2

    src = Path(args.src)
    names = sorted(p.name for p in (src / "HR").glob("*.png"))[: args.limit]
    manifest = []
    t0 = time.time()
    for idx, n in enumerate(names, 1):
        hr = load01(src / "HR" / n)
        ref = load01(src / "Ref" / n)
        lr = load01(src / "LR_x8" / n)
        l1 = np.asarray(Image.open(LAB / "label1" / n).convert("RGB"))
        l2 = np.asarray(Image.open(LAB / "label2" / n).convert("RGB"))
        C = (l1 != l2).any(axis=2)
        U = ~C
        hr_t, ref_t, lr_t = to_t(hr) * 2 - 1, to_t(ref) * 2 - 1, to_t(lr) * 2 - 1

        cdir = cand_root / Path(n).stem
        cdir.mkdir(exist_ok=True)
        cands = {}
        # non-inference candidates
        cands["hr"] = hr
        cands["bicubic"] = lr
        cands["refcopy"] = ref
        cands["refcopy_shift8"] = (translate(ref_t, 8, 8)[0].permute(1, 2, 0).cpu().numpy() + 1) / 2
        cands["refcopy_shift16"] = (translate(ref_t, 16, 16)[0].permute(1, 2, 0).cpu().numpy() + 1) / 2
        cands["refcopy_rot15"] = ndrotate(ref, 15, reshape=False, mode="reflect", order=1)
        cands["hr_noise"] = np.clip(hr + np.random.RandomState(idx).normal(0, 0.06, hr.shape), 0, 1)
        cands["hr_blur"] = gaussian_filter(hr, sigma=(2, 2, 0))
        # DS-DiT inference candidates
        for w in omegas:
            cands[f"dsdit_w{w:g}"] = dsdit(lr_t, ref_t, w, idx)
        cands["dsdit_misalign8"] = dsdit(lr_t, translate(ref_t, 8, 8), 1.2, idx + 1000)
        cands["dsdit_misalign16"] = dsdit(lr_t, translate(ref_t, 16, 16), 1.2, idx + 2000)
        base_out = cands[f"dsdit_w{omegas[1]:g}"]
        cands["dsdit_noise"] = np.clip(base_out + np.random.RandomState(idx + 7).normal(0, 0.05, hr.shape), 0, 1)

        rec = {"name": n, "change_frac": float(C.mean()), "candidates": []}
        hr_tt = to_t(hr)
        for tag, arr in cands.items():
            arr = np.clip(arr, 0, 1).astype(np.float32)
            p = cdir / f"{tag}.png"
            to_pil(arr).save(p)
            m_hr_u = mse_region(arr, hr, U)
            m_hr_c = mse_region(arr, hr, C)
            m_ref_c = mse_region(arr, ref, C)
            ft_c = m_hr_c - m_ref_c
            lp = float(lpips(to_t(arr), hr_tt).mean())
            Q = -lp - args.gamma * max(ft_c, 0.0)
            rec["candidates"].append({"type": tag, "path": str(p), "Q": Q,
                                      "lpips": lp, "ft_C": ft_c,
                                      "mse_hr_u": m_hr_u, "mse_hr_c": m_hr_c})
        # pairwise preferences by Q margin
        cs = sorted(rec["candidates"], key=lambda c: c["Q"], reverse=True)
        rec["ranking"] = [c["type"] for c in cs]
        manifest.append(rec)
        print(f"[{idx}/{len(names)}] {n} cf={C.mean():.2f} | best {cs[0]['type']} "
              f"worst {cs[-1]['type']} | {time.time()-t0:.0f}s", flush=True)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    # summary
    import collections
    worst = collections.Counter(r["ranking"][-1] for r in manifest)
    best = collections.Counter(r["ranking"][0] for r in manifest)
    print("\nmost-often BEST:", dict(best))
    print("most-often WORST:", dict(worst))
    print(f"saved {len(manifest)} samples -> {out/'manifest.json'}")


if __name__ == "__main__":
    main()
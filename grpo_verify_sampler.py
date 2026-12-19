"""A/B check: the GRPO sampler must match the original infer_sr sampler.

    python grpo_verify_sampler.py --ckpt results/001-dsdit/checkpoints/0030000.pt --steps 40

Runs, on the same image and the same initial noise:
  1. VAE round-trip (sanity, ~0.04)
  2. our  grpo_sample_euler   (grpo_dsdit_sr.DSDiT)
  3. the original infer_sr path (models.dsdit_sr.DSDiT + DSDiTSampler + sample_euler)

Ours and the original should agree to within a few 1e-3 LPIPS.
"""
import argparse
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from torchvision import transforms

from models.grpo_dsdit_sr import DSDiT as GrpoDSDiT
from models.grpo_samplers import grpo_sample_euler
from models.model_wrappers import SD3LatentFormat, SDVAE, ModelSamplingDiscreteFlow
from models.dsdit_sr import DSDiT as OrigDSDiT
from models.samplers import sample_euler
from infer_sr import DSDiTSampler


def load_vae(path, device):
    vae = SDVAE(dtype=torch.float16, device=device)
    with safe_open(path, "pt", device="cpu") as f:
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
                obj.requires_grad_(False)
                obj.set_(f.get_tensor(key).to(device=device, dtype=torch.float16))
            except Exception:
                pass
    return vae.eval()


def build(cls, ckpt_path, device):
    m = cls(input_size=None, pos_embed_max_size=192, patch_size=2, in_channels=16,
            depth=24, num_patches=36864, qk_norm=None, rmsnorm=False,
            device=device, dtype=torch.bfloat16)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pretrained_model", default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--data", default="data/grpo_val")
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(0)
    vae = load_vae(args.pretrained_model, device)
    fmt = SD3LatentFormat()

    import pyiqa
    lpips = pyiqa.create_metric("lpips", device=device,
                                pretrained_model_path="data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth")
    from grpo_train import ssim_torch

    name = sorted(p.name for p in (Path(args.data) / "HR").glob("*.png"))[0]

    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])

    def load(split):
        return tf(Image.open(Path(args.data) / split / name).convert("RGB")).unsqueeze(0).to(device)

    hr, lr, ref = load("HR"), load("LR_x8"), load("Ref")
    with torch.no_grad():
        lr_lat = fmt.process_in(vae.encode(lr)).to(torch.bfloat16)
        ref_lat = fmt.process_in(vae.encode(ref)).to(torch.bfloat16)
        rec = vae.decode(vae.encode(hr)).float()

    def score(img):
        a = ((img.clamp(-1, 1) + 1) / 2)
        b = ((hr.clamp(-1, 1) + 1) / 2)
        return float(lpips(a, b).mean()), float(ssim_torch(a, b))

    print(f"image: {name}")
    print(f"VAE round-trip          | lpips {score(rec)[0]:.4f} | ssim {score(rec)[1]:.4f}")

    ms = ModelSamplingDiscreteFlow(shift=3.0)
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min), args.steps, device=device)
    sig = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])
    g = torch.Generator(device=device).manual_seed(1234)
    xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)

    # ---- ours ----
    model = build(GrpoDSDiT, args.ckpt, device)
    with torch.no_grad():
        x0 = grpo_sample_euler(model, xT, lr_lat, ref_lat, sig, None)
        img = vae.decode(fmt.process_out(x0)).float()
    print(f"GRPO sampler {args.steps:2d} steps | lpips {score(img)[0]:.4f} | ssim {score(img)[1]:.4f}")
    del model
    torch.cuda.empty_cache()

    # ---- original infer_sr path ----
    model_o = build(OrigDSDiT, args.ckpt, device)
    sampler = DSDiTSampler(model_o, ms, ref_scale=1.0, autog=False)
    with torch.no_grad():
        x0 = sample_euler(sampler, xT.clone(), lr_lat, ref_lat, sig)
        img = vae.decode(fmt.process_out(x0)).float()
    print(f"original {args.steps:2d} steps    | lpips {score(img)[0]:.4f} | ssim {score(img)[1]:.4f}")


if __name__ == "__main__":
    main()

"""Inference with a GDPO LoRA checkpoint, using the baseline protocol.

Loads the frozen base + a trained LoRA adapter, then runs the same sampler as
infer_sr.py (40-step Euler, shift 3.0, AG omega=1.2, seed 0) so outputs are
directly comparable to the baseline reproduction.

    python grpo_gdpo_infer.py --lora_ckpt results/gdpo_0030000/gdpo_lora_000200.pt \
        --val data/grpo_val --output_dir preset/output/gdpo_step200 --omega 1.2
"""
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from infer_sr import DSDiTSampler, load_vae
from models.dsdit_sr import DSDiT
from models.lora import inject_lora, set_lora_active
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from models.samplers import sample_euler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--lora_ckpt", default=None, help="omit for pure base model (matched-seed baseline)")
    ap.add_argument("--pretrained_model",
                    default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--val", default="data/grpo_val", help="dir with HR/LR_x8/Ref")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--shift", type=float, default=3.0)
    ap.add_argument("--omega", type=float, default=1.2)
    ap.add_argument("--no_autog", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = "cuda"
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = DSDiT(input_size=None, pos_embed_max_size=192, patch_size=2, in_channels=16,
                  depth=24, num_patches=36864, qk_norm=None, rmsnorm=False,
                  device=device, dtype=torch.bfloat16)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    del ck
    if args.lora_ckpt:
        lora_ck = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
        rank = lora_ck.get("args", {}).get("rank", 8)
        alpha = lora_ck.get("args", {}).get("alpha", 16)
        inject_lora(model, rank=rank, alpha=alpha)
        missing, unexpected = model.load_state_dict(lora_ck["lora"], strict=False)
        assert not unexpected, f"unexpected LoRA keys: {unexpected[:5]}"
        set_lora_active(model, True)
        print(f"loaded LoRA rank={rank} alpha={alpha} from {args.lora_ckpt}")
    else:
        print("pure base model (no LoRA) — matched-seed baseline")
    model.eval()

    vae = load_vae(args.pretrained_model, device)
    fmt = SD3LatentFormat()
    ms = ModelSamplingDiscreteFlow(shift=args.shift)
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min),
                        args.steps, device=device)
    sigmas = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])
    sampler = DSDiTSampler(model, ms, ref_scale=1.0, autog=not args.no_autog,
                           ref_scale_weak=0.0, guidance=args.omega)

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    val = Path(args.val)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (val / "HR").glob("*.png"))
    if args.limit:
        names = names[: args.limit]

    for i, name in enumerate(names, 1):
        lr = tf(Image.open(val / "LR_x8" / name).convert("RGB")).unsqueeze(0).to(device)
        ref = tf(Image.open(val / "Ref" / name).convert("RGB")).unsqueeze(0).to(device)
        lr_lat = fmt.process_in(vae.encode(lr))
        ref_lat = fmt.process_in(vae.encode(ref))
        g = torch.Generator(device=device).manual_seed(args.seed * 100000 + i - 1)
        xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)
        x0 = sample_euler(sampler, xT, lr_lat, ref_lat, sigmas)
        img = vae.decode(fmt.process_out(x0)).float().clamp(-1, 1)
        save_image(img, out / name, normalize=True, value_range=(-1, 1))
        if i % 10 == 0 or i == len(names):
            print(f"{i}/{len(names)}", flush=True)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
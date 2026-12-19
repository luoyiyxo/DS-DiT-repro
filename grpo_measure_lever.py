"""Measure how much leverage the PLW gate actually has.

For each validation image:
  1. cosine(H_l, H_r) and ||zero_proj(fused)|| / ||H_z|| per block
     (how similar the two conditioning streams are, how big the PLW
      contribution is relative to the token stream)
  2. LPIPS with the gate forced to all-LR  (alpha = (1, 0))
  3. LPIPS with the gate forced to all-Ref (alpha = (0, 1))
  4. LPIPS with 6 Dirichlet(kappa=8) gate samples (same initial noise)

If (2) and (3) are within ~0.005 LPIPS, or cos > 0.95, or the PLW
contribution is < 1% of the stream, the gate has little leverage and no
amount of RL tuning will help.

    python grpo_measure_lever.py --ckpt results/001-dsdit/checkpoints/0030000.pt --images 2 --draws 6
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from models.grpo_dsdit_sr import DSDiT, PatchLevelWeighting
from models.grpo_gate_policy import GateCtx
from models.grpo_samplers import grpo_sample_euler
from models.model_wrappers import SD3LatentFormat, ModelSamplingDiscreteFlow
from grpo_train import load_vae, ssim_torch

FORCE = {"w": None}
_ORIG = PatchLevelWeighting.forward


def _patched(self, lr_out, ref_out, x_out, ctx=None):
    if FORCE["w"] is not None:
        w = torch.tensor(FORCE["w"], device=lr_out.device, dtype=lr_out.dtype)
        w = w.view(1, 1, 2).expand(1, lr_out.shape[1], 2)
        return self.zero_proj(w[..., 0:1] * lr_out + w[..., 1:2] * ref_out)
    return _ORIG(self, lr_out, ref_out, x_out, ctx=ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/001-dsdit/checkpoints/0030000.pt")
    ap.add_argument("--pretrained_model", default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--data", default="data/grpo_val")
    ap.add_argument("--images", type=int, default=2)
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()

    device = "cuda"
    torch.manual_seed(0)
    PatchLevelWeighting.forward = _patched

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

    import pyiqa
    lpips = pyiqa.create_metric("lpips", device=device,
                                pretrained_model_path="data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth")

    ms = ModelSamplingDiscreteFlow(shift=3.0)
    ts = torch.linspace(ms.timestep(ms.sigma_max), ms.timestep(ms.sigma_min), args.steps, device=device)
    sig = torch.cat([ms.sigma(ts), torch.zeros(1, device=device)])

    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    names = sorted(p.name for p in (Path(args.data) / "HR").glob("*.png"))[: args.images]

    # per-block statistics collected during a deterministic rollout
    stats = {}
    hooks = []
    for bi, block in enumerate(model.joint_blocks):
        def make_hook(bi):
            def hook(mod, inp, out):
                lr_out, ref_out, x_out = inp[0], inp[1], inp[2]
                cos = F.cosine_similarity(lr_out.float(), ref_out.float(), dim=-1).mean().item()
                ratio = (out.float().norm(dim=-1).mean() /
                         x_out.float().norm(dim=-1).mean()).item()
                with torch.no_grad():
                    logits = mod.gate(torch.cat([lr_out, ref_out, x_out], dim=-1))
                    a_ref = torch.softmax(logits.float(), dim=-1)[..., 1].mean().item()
                stats.setdefault(bi, []).append((cos, ratio, a_ref))
            return hook
        hooks.append(block.weighting.register_forward_hook(make_hook(bi)))

    def score(img, hr):
        a = ((img.clamp(-1, 1) + 1) / 2)
        b = ((hr.clamp(-1, 1) + 1) / 2)
        return float(lpips(a, b).mean()), float(ssim_torch(a, b))

    summary = []
    for name in names:
        def load(split):
            return tf(Image.open(Path(args.data) / split / name).convert("RGB")).unsqueeze(0).to(device)
        hr, lr, ref = load("HR"), load("LR_x8"), load("Ref")
        with torch.no_grad():
            lr_lat = fmt.process_in(vae.encode(lr)).to(torch.bfloat16)
            ref_lat = fmt.process_in(vae.encode(ref)).to(torch.bfloat16)
        g = torch.Generator(device=device).manual_seed(1234)
        xT = torch.randn(1, 16, 64, 64, device=device, dtype=torch.float32, generator=g)

        print(f"\n=== image {name}")
        stats.clear()
        FORCE["w"] = None
        with torch.no_grad():
            x0 = grpo_sample_euler(model, xT, lr_lat, ref_lat, sig, None)
            img = vae.decode(fmt.process_out(x0)).float()
        soft = score(img, hr)
        print(f"  soft (baseline)        | lpips {soft[0]:.4f} | ssim {soft[1]:.4f}")

        for bi in [0, 6, 12, 18, 23]:
            v = stats.get(bi, [])
            if v:
                cos = sum(x[0] for x in v) / len(v)
                ratio = sum(x[1] for x in v) / len(v)
                aref = sum(x[2] for x in v) / len(v)
                print(f"  block {bi:2d} | cos(Hl,Hr) {cos:.3f} | ||PLW||/||Hz|| {ratio * 100:5.2f}% "
                      f"| alpha_ref {aref:.4f}")

        extremes = {}
        for tag, wv in [("all-LR ", (1.0, 0.0)), ("all-Ref", (0.0, 1.0))]:
            FORCE["w"] = wv
            with torch.no_grad():
                x0 = grpo_sample_euler(model, xT, lr_lat, ref_lat, sig, None)
                img = vae.decode(fmt.process_out(x0)).float()
            s = score(img, hr)
            extremes[tag] = s[0]
            print(f"  forced {tag}          | lpips {s[0]:.4f} | ssim {s[1]:.4f}")
        FORCE["w"] = None

        vals = []
        for _d in range(args.draws):
            ctx = GateCtx(kappa=args.kappa, mode="sample")
            with torch.no_grad():
                x0 = grpo_sample_euler(model, xT, lr_lat, ref_lat, sig, ctx)
                img = vae.decode(fmt.process_out(x0)).float()
            vals.append(score(img, hr)[0])
        import statistics
        print(f"  sampled kappa={args.kappa:g} x{args.draws} | lpips mean {statistics.mean(vals):.4f} "
              f"sd {statistics.pstdev(vals):.5f}")
        gap = abs(extremes["all-LR "] - extremes["all-Ref"])
        print(f"  GATE LEVERAGE (|all-LR - all-Ref|) = {gap:.4f} LPIPS")
        summary.append((name, soft[0], extremes["all-LR "], extremes["all-Ref"],
                        statistics.mean(vals), statistics.pstdev(vals), gap))

    for h in hooks:
        h.remove()

    print("\n================ SUMMARY ================")
    print(f"{'image':>10} {'soft':>7} {'allLR':>7} {'allRef':>7} {'sample':>7} {'sd':>8} {'gap':>7}")
    for s in summary:
        print(f"{s[0]:>10} {s[1]:7.4f} {s[2]:7.4f} {s[3]:7.4f} {s[4]:7.4f} {s[5]:8.5f} {s[6]:7.4f}")
    gap = sum(s[6] for s in summary) / len(summary)
    print(f"\nmean gate leverage = {gap:.4f} LPIPS")
    print("  > 0.02  -> the gate matters; GRPO is worth tuning")
    print("  0.005-0.02 -> weak but non-zero; needs much lower lr / KL")
    print("  < 0.005 -> the gate has almost no leverage; change the structure instead")


if __name__ == "__main__":
    main()

"""GPU probe for DS-DiT: build the model, load SD3 weights, measure memory/time.

Run on the GPU host, from the project root:
    python data/tools/gpu_probe.py --backward
    python data/tools/gpu_probe.py --vae

It does NOT touch the project code; it only imports it.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from safetensors import safe_open

from models.dsdit_sr import DSDiT
from models.model_wrappers import SDVAE

GB = 2 ** 30


def mem(tag=""):
    alloc = torch.cuda.memory_allocated() / GB
    peak = torch.cuda.max_memory_allocated() / GB
    free, total = (x / GB for x in torch.cuda.mem_get_info())
    print(f"  [{tag}] allocated={alloc:.2f} GB  peak={peak:.2f} GB  free={free:.2f}/{total:.2f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="preset/models/stable-diffusion-3-medium/sd3_medium.safetensors")
    ap.add_argument("--image_size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--backward", action="store_true", help="also try one AdamW train step")
    ap.add_argument("--vae", action="store_true", help="also test VAE encode/decode")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA 不可用，先解决 torch/驱动问题")
        return
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}  {p.total_memory / GB:.1f} GB  sm_{p.major}{p.minor}")
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}")
    mem("start")

    with safe_open(args.ckpt, "pt", device="cpu") as f:
        w = f.get_tensor("model.diffusion_model.x_embedder.proj.weight")
        patch, depth = int(w.shape[2]), int(w.shape[0]) // 64
        npos = int(f.get_tensor("model.diffusion_model.pos_embed").shape[1])
    print(f"ckpt: patch={patch} depth={depth} pos_embed_tokens={npos}")

    t0 = time.time()
    model = DSDiT(
        input_size=None, pos_embed_max_size=round(npos ** 0.5), patch_size=patch,
        in_channels=16, depth=depth, num_patches=npos, qk_norm=None,
        device="cuda", dtype=torch.bfloat16,
    )
    print(f"build model: {time.time() - t0:.1f}s")
    mem("after build")

    t0 = time.time()
    sd3 = {}
    with safe_open(args.ckpt, "pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.diffusion_model."):
                sd3[k[len("model.diffusion_model."):]] = f.get_tensor(k).to("cuda", torch.bfloat16)
    model._initialize_from_sd3(sd3)
    del sd3
    torch.cuda.empty_cache()
    print(f"load SD3 weights: {time.time() - t0:.1f}s")
    mem("after weights")

    # ---- forward ----
    h = args.image_size // 8
    x = torch.randn(args.batch, 16, h, h, device="cuda", dtype=torch.bfloat16)
    lr = torch.randn_like(x)
    ref = torch.randn_like(x)
    t = torch.rand(args.batch, device="cuda") * 1000
    for _ in range(2):
        with torch.no_grad():
            model(x, lr, ref, t)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n = 3
    t0 = time.time()
    with torch.no_grad():
        for _ in range(n):
            model(x, lr, ref, t)
    torch.cuda.synchronize()
    print(f"forward {args.image_size}px batch={args.batch}: {(time.time() - t0) / n:.2f}s/iter")
    mem("after forward")

    # ---- backward ----
    if args.backward:
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        opt.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        try:
            pred = model(x, lr, ref, t)
            loss = torch.nn.functional.mse_loss(pred.float(), torch.randn_like(pred).float())
            loss.backward()
            opt.step()
            print(f"train step batch={args.batch}: OK")
            mem("after train step")
        except torch.cuda.OutOfMemoryError:
            print(f"train step batch={args.batch}: OOM")
            mem("at OOM")
        finally:
            opt.zero_grad(set_to_none=True)
            del opt
            torch.cuda.empty_cache()

    # ---- VAE ----
    if args.vae:
        from train_sr import load_into
        vae = SDVAE(dtype=torch.float16)
        with safe_open(args.ckpt, "pt", device="cpu") as f:
            prefix = "first_stage_model." if any(k.startswith("first_stage_model.") for k in f.keys()) else ""
            load_into(f, vae, prefix, "cuda", torch.float16)
        vae.eval()
        img = torch.randn(1, 3, args.image_size, args.image_size, device="cuda", dtype=torch.float16)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad():
            z = vae.encode(img)
            out = vae.decode(z)
        torch.cuda.synchronize()
        print(f"VAE encode+decode {args.image_size}px: {time.time() - t0:.2f}s, "
              f"latent={tuple(z.shape)}, out={tuple(out.shape)}")
        mem("after vae")


if __name__ == "__main__":
    main()

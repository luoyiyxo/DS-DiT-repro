"""Reference-based SR metrics for a prediction folder vs a GT folder.

  python data/tools/eval_metrics.py --pred preset/output/second_x8 --gt data/second_processed/test/HR

Bicubic baseline example (LR_x8 is already the bicubic-upsampled LR):
  python data/tools/eval_metrics.py --pred data/second_processed/test/LR_x8 --gt data/second_processed/test/HR

Metrics: LPIPS / DISTS / CLIPIQA / MUSIQ (pyiqa), PSNR / SSIM (scikit-image).
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load(p):
    return Image.open(p).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--metrics", default="lpips,dists,clipiqa,musiq,psnr,ssim")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pred_dir, gt_dir = Path(args.pred), Path(args.gt)
    names = sorted(p.name for p in pred_dir.glob("*.png") if (gt_dir / p.name).exists())
    if args.limit:
        names = names[: args.limit]
    if not names:
        raise SystemExit("no overlapping *.png between pred and gt")
    print(f"{len(names)} images: {pred_dir} vs {gt_dir}")

    wanted = [m.strip() for m in args.metrics.split(",") if m.strip()]
    dev = args.device if torch.cuda.is_available() else "cpu"

    pyiqa_metrics = {}
    for m in ("lpips", "dists", "clipiqa", "musiq"):
        if m not in wanted:
            continue
        try:
            import pyiqa
            local = {
                "lpips": "data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth",
                "dists": "data/grpo_weights/DISTS_weights-f5e65c96.pth",
                "musiq": "data/grpo_weights/musiq_koniq_ckpt-e95806b9.pth",
            }
            kw = {}
            if local.get(m) and Path(local[m]).exists():
                kw["pretrained_model_path"] = local[m]
            pyiqa_metrics[m] = pyiqa.create_metric(m, device=dev, **kw)
            print(f"  loaded pyiqa metric: {m}")
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] {m} unavailable ({e})")

    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    wanted = [m for m in wanted if m in ("psnr", "ssim") or m in pyiqa_metrics]
    sums = {m: 0.0 for m in wanted}
    n = 0
    with torch.no_grad():
        for name in names:
            a, b = load(pred_dir / name), load(gt_dir / name)
            if a.size != b.size:
                b = b.resize(a.size, Image.BICUBIC)
            arr_a = np.asarray(a).astype(np.float32) / 255.0
            arr_b = np.asarray(b).astype(np.float32) / 255.0

            for m, fn in pyiqa_metrics.items():
                ta = torch.from_numpy(arr_a).permute(2, 0, 1).unsqueeze(0).to(dev)
                tb = torch.from_numpy(arr_b).permute(2, 0, 1).unsqueeze(0).to(dev)
                sums[m] += float(fn(ta, tb).mean())

            if "psnr" in sums:
                sums["psnr"] += peak_signal_noise_ratio(arr_b, arr_a, data_range=1.0)
            if "ssim" in sums:
                sums["ssim"] += structural_similarity(arr_b, arr_a, channel_axis=2, data_range=1.0)
            n += 1

    print("\n=== results ===")
    for m in wanted:
        print(f"{m:>8}: {sums[m] / n:.4f}")
    print(f"{'n':>8}: {n}")


if __name__ == "__main__":
    main()

"""Paired per-image comparison of two SR output folders against HR.

Reports mean metric delta, win rate, and a paired significance test so that a
claimed improvement is not just aggregate noise. Lower-is-better metrics
(lpips/dists) count a win when pred_b < pred_a.

    python paired_analysis.py --pred_a preset/output/base_test_matched \
        --pred_b preset/output/gdpo_best_test --gt data/test_subset/HR --metric lpips
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LOWER = {"lpips", "dists"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_a", required=True)
    ap.add_argument("--pred_b", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--metric", default="lpips")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pyiqa
    local = {
        "lpips": "data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth",
        "dists": "data/grpo_weights/DISTS_weights-f5e65c96.pth",
        "musiq": "data/grpo_weights/musiq_koniq_ckpt-e95806b9.pth",
    }
    kw = {"pretrained_model_path": local[args.metric]} if args.metric in local else {}
    fn = pyiqa.create_metric(args.metric, device=dev, **kw)

    a_dir, b_dir, gt = Path(args.pred_a), Path(args.pred_b), Path(args.gt)
    names = sorted(p.name for p in gt.glob("*.png")
                   if (a_dir / p.name).exists() and (b_dir / p.name).exists())

    def load01(p):
        return torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0) \
            .permute(2, 0, 1).unsqueeze(0).to(dev)

    va, vb = [], []
    with torch.no_grad():
        for n in names:
            g = load01(gt / n)
            va.append(float(fn(load01(a_dir / n), g).mean()))
            vb.append(float(fn(load01(b_dir / n), g).mean()))
    va, vb = np.array(va), np.array(vb)
    delta = vb - va
    lower = args.metric in LOWER
    wins = int((delta < 0).sum()) if lower else int((delta > 0).sum())
    n = len(names)

    lines = []
    lines.append(f"# Paired comparison: {args.metric}  (n={n})")
    lines.append(f"A = {args.pred_a}")
    lines.append(f"B = {args.pred_b}")
    lines.append(f"mean A = {va.mean():.5f} | mean B = {vb.mean():.5f} | "
                 f"mean delta(B-A) = {delta.mean():+.5f}")
    lines.append(f"B better on {wins}/{n} images ({100 * wins / n:.1f}%)")
    try:
        from scipy import stats
        t, p = stats.ttest_rel(vb, va)
        w, wp = stats.wilcoxon(vb, va)
        lines.append(f"paired t-test: t={t:.3f}, p={p:.4g}")
        lines.append(f"Wilcoxon signed-rank: p={wp:.4g}")
    except Exception as e:  # noqa: BLE001
        se = delta.std(ddof=1) / np.sqrt(n)
        lines.append(f"paired t-stat = {delta.mean() / se:.3f} (scipy unavailable: {e})")
    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n")


if __name__ == "__main__":
    main()
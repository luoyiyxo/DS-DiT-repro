"""Data discrimination check for a RS RefSR reference-aware reward model.

Core question: does a reference-aware / change-aware quality criterion provide
ranking signal BEYOND plain full-reference LPIPS? If candidates are ranked
identically by both, a learned reward adds nothing; if they disagree (e.g. a
blind Ref-copy looks OK to LPIPS but is penalised for false transfer in changed
regions), the reference-aware signal is valuable.

Candidates per val image (all existing files, no new inference):
  bicubic = LR_x8, refcopy = Ref (blind reference transfer),
  w1.0 / w1.2 / w1.8 (DS-DiT AG), gdpo (GDPO-R0), HR (upper bound).

Reports: candidate quality spread, Spearman(LPIPS rank, ref-aware rank), and
whether ref-aware penalises blind Ref-copy / high-omega false transfer.

    python data_discrimination_check.py --images 20
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import stats

DSDIT = Path("/home/feifeng/paper_repro/DS-DiT")
VAL = DSDIT / "data/grpo_val"
LAB = Path("/home/feifeng/paper_repro/DS-DiT/data/second_dataset/SECOND_total_test/test")
SWEEP = DSDIT / "data/reports/omega_sweep/images"


def load01(p):
    return np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0


def mse_region(a, b, mask):
    d = ((a - b) ** 2).mean(axis=2)
    return float(d[mask].mean()) if mask.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--out", default=str(DSDIT / "data/reports/data_discrimination.txt"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pyiqa
    lpips = pyiqa.create_metric("lpips", device=dev,
                                pretrained_model_path=str(DSDIT / "data/grpo_weights/LPIPS_v0.1_alex-df73285e.pth"))

    def to_t(a):
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(dev)

    names = sorted(p.name for p in (VAL / "HR").glob("*.png"))[: args.images]
    cand_paths = {
        "bicubic": lambda n: VAL / "LR_x8" / n,
        "refcopy": lambda n: VAL / "Ref" / n,
        "w1.0": lambda n: SWEEP / "w1" / n,
        "w1.2": lambda n: SWEEP / "w1.2" / n,
        "w1.8": lambda n: SWEEP / "w1.8" / n,
        "gdpo": lambda n: DSDIT / "preset/output/gdpo_step100" / n,
        "HR": lambda n: VAL / "HR" / n,
    }

    spreads, spearmans = [], []
    refcopy_lp_rank, refcopy_q_rank = [], []
    rows = []
    for n in names:
        hr = load01(VAL / "HR" / n)
        ref = load01(VAL / "Ref" / n)
        l1 = np.asarray(Image.open(LAB / "label1" / n).convert("RGB"))
        l2 = np.asarray(Image.open(LAB / "label2" / n).convert("RGB"))
        C = (l1 != l2).any(axis=2)
        U = ~C
        hr_t = to_t(hr)

        lp, q = {}, {}
        for tag, fn in cand_paths.items():
            out = load01(fn(n))
            lp[tag] = float(lpips(to_t(out), hr_t).mean())
            m_hr_u = mse_region(out, hr, U)
            m_hr_c = mse_region(out, hr, C)
            m_ref_c = mse_region(out, ref, C)
            ft_c = m_hr_c - m_ref_c                 # + => false transfer
            q[tag] = -(0.5 * m_hr_u + 0.5 * m_hr_c) - args.gamma * max(ft_c, 0.0)
        # ranking: lower LPIPS better; higher Q better
        tags = list(cand_paths)
        lp_rank = stats.rankdata([lp[t] for t in tags])           # 1 = best (low lpips)
        q_rank = stats.rankdata([-q[t] for t in tags])            # 1 = best (high Q)
        rho, _ = stats.spearmanr([lp[t] for t in tags], [-q[t] for t in tags])
        spearmans.append(rho)
        spreads.append(max(lp.values()) - min(lp.values()))
        refcopy_lp_rank.append(lp_rank[tags.index("refcopy")])
        refcopy_q_rank.append(q_rank[tags.index("refcopy")])
        rows.append((n, lp, q, rho))

    lines = [f"# Data discrimination check ({len(names)} val images, gamma={args.gamma})"]
    lines.append(f"mean candidate LPIPS spread (max-min) = {np.mean(spreads):.4f}")
    lines.append(f"mean Spearman(LPIPS, ref-aware) = {np.mean(spearmans):.3f}  "
                 f"(1.0 = identical ranking, low = ref-aware adds signal)")
    lines.append(f"refcopy mean rank: by LPIPS {np.mean(refcopy_lp_rank):.2f}/7 | "
                 f"by ref-aware {np.mean(refcopy_q_rank):.2f}/7  (7=worst)")
    lines.append("\nper-image example (first 3):")
    for n, lp, q, rho in rows[:3]:
        lines.append(f"  {n} rho={rho:.2f}")
        for t in cand_paths:
            lines.append(f"    {t:8s} LPIPS {lp[t]:.4f} | Qref {q[t]:+.4f}")
    report = "\n".join(lines)
    print(report)
    Path(args.out).write_text(report + "\n")
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
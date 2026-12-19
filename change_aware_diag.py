"""Change-aware reward diagnostic (Route C, zero-training).

Tests the core premise of a change-aware RefSR reward: does amplifying the
reference (omega) improve texture transfer in UNCHANGED regions while worsening
FALSE transfer in CHANGED regions -- a trade-off that global LPIPS averages away?

Reuses the omega-sweep outputs (50 val images x 5 omega) and SECOND change masks
(label1 != label2). No inference, no training -- pure pixel analysis + the LPIPS
already recorded in omega_sweep/records.json.

Per changed pixel, HR is the truth and Ref is outdated. A model that blindly
copies Ref yields output~=Ref there (MSE_Ref small, MSE_HR large). Define
    false_transfer_C = MSE_HR_C - MSE_Ref_C
positive => output resembles the outdated Ref more than the truth (bad).

    python change_aware_diag.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

VAL = Path("data/grpo_val")
LAB = Path("data/second_dataset/SECOND_total_test/test")
SWEEP = Path("data/reports/omega_sweep")
OMEGAS = [1.0, 1.2, 1.4, 1.6, 1.8]


def load01(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def mse_region(a, b, mask):
    d = ((a - b) ** 2).mean(axis=2)
    return float(d[mask].mean()) if mask.any() else float("nan")


def psnr(mse):
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def main():
    names = sorted(p.name for p in (VAL / "HR").glob("*.png"))
    records = {r["name"]: r["scores"] for r in
               json.load(open(SWEEP / "records.json"))["records"]}

    rows = []
    for name in names:
        hr = load01(VAL / "HR" / name)
        ref = load01(VAL / "Ref" / name)
        l1 = np.asarray(Image.open(LAB / "label1" / name).convert("RGB"))
        l2 = np.asarray(Image.open(LAB / "label2" / name).convert("RGB"))
        C = (l1 != l2).any(axis=2)
        U = ~C
        cf = float(C.mean())
        dist_HR_Ref_C = mse_region(hr, ref, C)  # how different truth is from Ref in C

        per_w = {}
        for w in OMEGAS:
            out = load01(SWEEP / "images" / f"w{w:g}" / name)
            m_hr_c = mse_region(out, hr, C)
            m_ref_c = mse_region(out, ref, C)
            m_hr_u = mse_region(out, hr, U)
            per_w[w] = {
                "psnr_U": psnr(m_hr_u),
                "psnr_C": psnr(m_hr_c),
                "mse_ref_C": m_ref_c,
                "ft_C": m_hr_c - m_ref_c,        # + => false transfer
                "lpips": records[name][f"{w:.1f}"]["lpips"],
                "dists": records[name][f"{w:.1f}"]["dists"],
            }
        rows.append({"name": name, "cf": cf, "dist_C": dist_HR_Ref_C, "w": per_w})

    # ---- aggregate by omega ----
    keys = ["psnr_U", "psnr_C", "mse_ref_C", "ft_C", "lpips", "dists"]
    agg = {w: {k: float(np.nanmean([r["w"][w][k] for r in rows])) for k in keys}
           for w in OMEGAS}

    lines = []
    lines.append(f"# Change-aware diagnostic ({len(rows)} val images)")
    lines.append(f"mean change fraction = {np.mean([r['cf'] for r in rows]):.3f}\n")
    lines.append("## Region metrics vs omega (means)")
    lines.append(f"{'omega':>6} " + " ".join(f"{k:>10}" for k in keys))
    for w in OMEGAS:
        lines.append(f"{w:>6g} " + " ".join(f"{agg[w][k]:>10.4f}" for k in keys))

    # ---- candidate change-aware rewards: optimal omega vs LPIPS ----
    lines.append("\n## Optimal omega under different objectives")
    lpips_opt = min(OMEGAS, key=lambda w: agg[w]["lpips"])
    dists_opt = min(OMEGAS, key=lambda w: agg[w]["dists"])
    lines.append(f"global LPIPS optimal omega = {lpips_opt:g}")
    lines.append(f"global DISTS optimal omega = {dists_opt:g}")
    # change-aware: reward unchanged fidelity + changed fidelity, penalise false transfer
    for gamma in (0.5, 1.0, 2.0):
        def R(w):
            a = agg[w]
            return 0.5 * a["psnr_U"] + 0.5 * a["psnr_C"] - gamma * max(a["ft_C"], 0)
        opt = max(OMEGAS, key=R)
        lines.append(f"change-aware (gamma={gamma}) optimal omega = {opt:g} "
                     f"| R(1.0)={R(1.0):.3f} R(1.2)={R(1.2):.3f} R(1.4)={R(1.4):.3f}")

    # ---- per-image: does change fraction predict preferred omega? ----
    lines.append("\n## Per-image structure")
    cf = np.array([r["cf"] for r in rows])
    lp_best = np.array([min(OMEGAS, key=lambda w: r["w"][w]["lpips"]) for r in rows])
    ft_best = np.array([min(OMEGAS, key=lambda w: r["w"][w]["ft_C"]) for r in rows])
    lines.append(f"corr(change_frac, LPIPS-optimal omega) = {np.corrcoef(cf, lp_best)[0,1]:+.3f}")
    lines.append(f"corr(change_frac, min-false-transfer omega) = {np.corrcoef(cf, ft_best)[0,1]:+.3f}")
    # split images into high/low change halves
    med = np.median(cf)
    for tag, sel in [("low-change", cf <= med), ("high-change", cf > med)]:
        sub = [r for r, s in zip(rows, sel) if s]
        a = {w: float(np.mean([r["w"][w]["lpips"] for r in sub])) for w in OMEGAS}
        af = {w: float(np.mean([r["w"][w]["ft_C"] for r in sub])) for w in OMEGAS}
        lines.append(f"{tag} (n={len(sub)}): LPIPS-opt omega={min(OMEGAS,key=lambda w:a[w]):g} "
                     f"| ft_C-opt omega={min(OMEGAS,key=lambda w:af[w]):g} "
                     f"| ft_C@1.2={af[1.2]:+.4f} ft_C@1.8={af[1.8]:+.4f}")

    report = "\n".join(lines)
    print(report)
    out = SWEEP / "change_aware_diag.txt"
    out.write_text(report + "\n")
    json.dump({"agg": agg, "rows": rows}, open(SWEEP / "change_aware_diag.json", "w"), indent=2)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
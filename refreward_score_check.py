"""Validate whether the RefReward-SR MLLM reward gives useful signal for DS-DiT.

Scores existing DS-DiT outputs (baseline vs GDPO-R0 vs HR) conditioned on LR using
the released RefReward-SR Qwen3-VL-8B reward model. Checks:
  * does it discriminate baseline vs GDPO (spread)?
  * which does it prefer (vs LPIPS, which prefers GDPO)?
  * does it rank HR highest (sanity)?

Run with the refreward env. From the DS-DiT directory:
    /home/feifeng/miniconda3/envs/refreward/bin/python refreward_score_check.py --images 10
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DSDIT = Path("/home/feifeng/paper_repro/DS-DiT")
REPO = Path("/home/feifeng/paper_repro/RefReward-SR/RefReward-SR")
sys.path.insert(0, str(REPO))
from test_single import load_model, _score_with_inputs  # noqa: E402

MODEL = "/home/feifeng/paper_repro/RefReward-SR/weights/RefReward-SR/checkpoint-1200"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=10)
    ap.add_argument("--mode", default="fast", choices=["fast", "think"])
    ap.add_argument("--out", default=str(DSDIT / "data/reports/refreward_score_check.txt"))
    args = ap.parse_args()

    val = DSDIT / "data/grpo_val"
    base_dir = DSDIT / "data/reports/omega_sweep/images/w1.2"
    gdpo_dir = DSDIT / "preset/output/gdpo_step100"
    names = sorted(p.name for p in (val / "HR").glob("*.png"))[: args.images]

    print("loading RefReward-SR model...")
    model, processor = load_model(MODEL)

    rows = []
    for i, n in enumerate(names, 1):
        lr = str(val / "LR_x8" / n)
        scores = {}
        for tag, p in [("base", base_dir / n), ("gdpo", gdpo_dir / n), ("HR", val / "HR" / n)]:
            s, _ = _score_with_inputs(lr, str(p), model, processor, args.mode)
            scores[tag] = s
        rows.append((n, scores))
        print(f"[{i}/{len(names)}] {n} | base {scores['base']:.2f} | "
              f"gdpo {scores['gdpo']:.2f} | HR {scores['HR']:.2f}", flush=True)

    base = np.array([r[1]["base"] for r in rows])
    gdpo = np.array([r[1]["gdpo"] for r in rows])
    hr = np.array([r[1]["HR"] for r in rows])
    lines = [f"# RefReward-SR reward check ({len(rows)} val images, mode={args.mode})"]
    lines.append(f"mean score: base {base.mean():.3f} | gdpo {gdpo.mean():.3f} | HR {hr.mean():.3f}")
    lines.append(f"sd:         base {base.std():.3f} | gdpo {gdpo.std():.3f} | HR {hr.std():.3f}")
    wins = int((gdpo > base).sum())
    lines.append(f"GDPO scored higher than base on {wins}/{len(rows)} images")
    lines.append(f"mean(GDPO-base) = {(gdpo - base).mean():+.3f}")
    lines.append(f"HR highest on {int((hr >= np.maximum(base, gdpo)).sum())}/{len(rows)} images")
    report = "\n".join(lines)
    print("\n" + report)
    Path(args.out).write_text(report + "\n")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
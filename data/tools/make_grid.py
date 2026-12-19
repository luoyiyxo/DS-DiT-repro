"""Build a comparison grid: LR | Ref | checkpoints... | HR for a few test samples."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS = [("LR", "data/test_subset/LR_x8"), ("Ref", "data/test_subset/Ref"),
        ("10k", "preset/output/10k_noag"), ("20k", "preset/output/20k_noag"),
        ("30k", "preset/output/30k_noag"), ("30k+AG", "preset/output/30k_ag"),
        ("HR", "data/test_subset/HR")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", default="data/reports/l1_grid.png")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    names = args.names
    s = args.size
    pad, top = 4, 26
    W = len(COLS) * (s + pad) + pad
    H = len(names) * (s + pad) + pad + top
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=18)
    except Exception:
        font = None

    for c, (label, d) in enumerate(COLS):
        x = pad + c * (s + pad)
        draw.text((x + 4, 4), label, fill="black", font=font)

    for r, name in enumerate(names):
        y = top + r * (s + pad) + pad
        for c, (label, d) in enumerate(COLS):
            p = Path(d) / name
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB").resize((s, s), Image.BICUBIC)
            canvas.paste(im, (pad + c * (s + pad), y))

    canvas.save(args.out)
    print(f"saved {args.out}  ({W}x{H})  samples={names}")


if __name__ == "__main__":
    main()

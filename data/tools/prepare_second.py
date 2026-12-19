"""Build DS-DiT triplets from the raw SECOND download.

Raw layout (untouched):
  data/second_dataset/SECOND_train_set/{im1,im2}/<id>.png
  data/second_dataset/SECOND_total_test/test/{im1,im2}/<id>.png

Output layout:
  data/second_processed/<split>/HR/<id>.png       <- im2 (later date, target)
  data/second_processed/<split>/Ref/<id>.png      <- im1 (earlier date, reference)
  data/second_processed/<split>/LR_x<scale>/<id>.png
        <- im2 bicubic down to 512/scale, then bicubic back to 512

This file lives outside the git-tracked project code (under data/).
"""
import argparse
import shutil
from pathlib import Path

from PIL import Image

SPLITS = {
    "train": ("data/second_dataset/SECOND_train_set", 2968),
    "test": ("data/second_dataset/SECOND_total_test/test", 1694),
}


def process_split(root: Path, out_root: Path, split: str, src_rel: str, scale: int,
                  limit: int = 0, overwrite: bool = False) -> tuple[int, int]:
    src = root / src_rel
    im1_dir, im2_dir = src / "im1", src / "im2"
    names1 = sorted(p.name for p in im1_dir.glob("*.png"))
    names2 = sorted(p.name for p in im2_dir.glob("*.png"))
    if set(names1) != set(names2):
        raise SystemExit(f"[{split}] im1/im2 name mismatch: {len(names1)} vs {len(names2)}")
    names = names1[:limit] if limit else names1

    dst = out_root / split
    hr_dir, ref_dir, lr_dir = dst / "HR", dst / "Ref", dst / f"LR_x{scale}"
    for d in (hr_dir, ref_dir, lr_dir):
        d.mkdir(parents=True, exist_ok=True)

    small = 512 // scale
    done = skipped = 0
    for i, name in enumerate(names, 1):
        hr_src, ref_src = im2_dir / name, im1_dir / name
        hr_dst, ref_dst, lr_dst = hr_dir / name, ref_dir / name, lr_dir / name

        if overwrite or not hr_dst.exists():
            shutil.copyfile(hr_src, hr_dst)
        if overwrite or not ref_dst.exists():
            shutil.copyfile(ref_src, ref_dst)
        if overwrite or not lr_dst.exists():
            with Image.open(hr_src) as im:
                im = im.convert("RGB").resize((small, small), Image.BICUBIC)
                im = im.resize((512, 512), Image.BICUBIC)
                im.save(lr_dst, format="PNG")
        done += 1
        if i % 200 == 0 or i == len(names):
            print(f"[{split}] {i}/{len(names)}", flush=True)

    with open(dst / "manifest.txt", "w") as f:
        f.write("\n".join(names) + "\n")
    return done, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="project root (contains data/)")
    ap.add_argument("--out", default="data/second_processed")
    ap.add_argument("--scale", type=int, default=8, choices=[8, 16])
    ap.add_argument("--splits", nargs="+", default=["train", "test"], choices=list(SPLITS))
    ap.add_argument("--limit", type=int, default=0, help="only first N pairs per split (debug)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_root = root / args.out
    for split in args.splits:
        src_rel, expect = SPLITS[split]
        n, _ = process_split(root, out_root, split, src_rel, args.scale,
                             limit=args.limit, overwrite=args.overwrite)
        print(f"[{split}] done: {n} pairs (expected {expect}) -> {out_root / split}", flush=True)


if __name__ == "__main__":
    main()

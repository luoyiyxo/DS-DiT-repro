"""Pick a fixed random subset of the processed test split (symlinks, no copies)."""
import argparse
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/second_processed/test")
    ap.add_argument("--dst", default="data/test_subset")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", nargs="+", default=["HR", "LR_x8", "Ref"])
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    names = sorted(p.name for p in (src / "HR").glob("*.png"))
    random.Random(args.seed).shuffle(names)
    names = sorted(names[: args.n])

    for split in args.splits:
        out = dst / split
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            link = out / name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to((src / split / name).resolve())

    (dst / "names.txt").write_text("\n".join(names) + "\n")
    print(f"{len(names)} images -> {dst}  (splits: {', '.join(args.splits)})")


if __name__ == "__main__":
    main()

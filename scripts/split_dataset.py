"""
Split a directory of labeled images (YOLO format) into train/val sets
and copy them into the dataset directory structure required by training/data.yaml.

YOLO label format: one .txt per image, same stem, containing:
    <class_id> <cx> <cy> <w> <h>   (normalized, one object per line)

Usage:
    python scripts/split_dataset.py --src /path/to/raw/session_dir
    python scripts/split_dataset.py --src /path/to/raw --split 0.85 --seed 42
    python scripts/split_dataset.py --src /path/to/raw --dst /custom/dataset/path

Resulting structure (appended, not replaced — safe to run multiple times):
    dataset/
    ├── images/train/   ← 80% of images
    ├── images/val/     ← 20% of images
    ├── labels/train/   ← matching .txt files
    └── labels/val/
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
DEFAULT_DST = REPO_ROOT / "dataset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split labeled frames into train/val")
    parser.add_argument("--src",   required=True,
                        help="Source directory containing images + matching .txt label files")
    parser.add_argument("--dst",   default=str(DEFAULT_DST),
                        help=f"Dataset root directory (default: {DEFAULT_DST})")
    parser.add_argument("--split", type=float, default=0.80,
                        help="Fraction of images for training (default: 0.80)")
    parser.add_argument("--seed",  type=int, default=42,
                        help="Random seed for reproducible split (default: 42)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would happen without copying files")
    return parser.parse_args()


def find_pairs(src: Path):
    """Return list of (image_path, label_path) tuples for images that have a matching label."""
    pairs = []
    unlabeled = []
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        label = img.with_suffix(".txt")
        if label.exists():
            pairs.append((img, label))
        else:
            unlabeled.append(img)
    return pairs, unlabeled


def copy_pair(img: Path, label: Path, split: str, dst: Path, dry_run: bool) -> None:
    img_dst   = dst / "images" / split / img.name
    label_dst = dst / "labels" / split / label.name

    if img_dst.exists():
        # Deduplicate: skip if already in dataset
        return

    if dry_run:
        print(f"  [DRY] {split}  {img.name}")
        return

    img_dst.parent.mkdir(parents=True, exist_ok=True)
    label_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img,   img_dst)
    shutil.copy2(label, label_dst)


def class_distribution(pairs) -> dict:
    dist = {}
    for _, label in pairs:
        for line in label.read_text().splitlines():
            parts = line.strip().split()
            if parts:
                cid = int(parts[0])
                dist[cid] = dist.get(cid, 0) + 1
    return dist


CLASS_NAMES = [
    "drawer_open", "drawer_closed", "hand_in_zone",
    "bill_visible", "coin_visible", "register_surface",
]


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        print(f"ERROR: source not found: {src}", file=sys.stderr)
        sys.exit(1)

    pairs, unlabeled = find_pairs(src)

    if not pairs:
        print(f"ERROR: no labeled image+txt pairs found in {src}", file=sys.stderr)
        print("  Make sure each image has a matching .txt file in YOLO format.")
        sys.exit(1)

    if unlabeled:
        print(f"WARNING: {len(unlabeled)} images without labels — skipping:")
        for p in unlabeled[:5]:
            print(f"  {p.name}")
        if len(unlabeled) > 5:
            print(f"  ... and {len(unlabeled)-5} more")

    # Shuffle and split
    random.seed(args.seed)
    shuffled = list(pairs)
    random.shuffle(shuffled)
    n_train = max(1, int(len(shuffled) * args.split))
    train_pairs = shuffled[:n_train]
    val_pairs   = shuffled[n_train:]

    print(f"\nSource : {src}")
    print(f"Dataset: {dst}")
    print(f"Split  : {len(train_pairs)} train / {len(val_pairs)} val "
          f"({args.split*100:.0f}/{(1-args.split)*100:.0f})")

    # Class distribution
    dist = class_distribution(pairs)
    print("\nAnnotation counts:")
    for cid, count in sorted(dist.items()):
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"class_{cid}"
        bar  = "█" * min(40, count // 5)
        warn = "  ← LOW" if count < 100 else ""
        print(f"  {cid} {name:<20} {count:5d}  {bar}{warn}")

    if not args.dry_run:
        print()

    for img, label in train_pairs:
        copy_pair(img, label, "train", dst, args.dry_run)
    for img, label in val_pairs:
        copy_pair(img, label, "val", dst, args.dry_run)

    if args.dry_run:
        print("\n(dry run — no files were copied)")
        return

    # Final counts in destination
    n_train_dst = len(list((dst / "images" / "train").glob("*"))) if (dst / "images" / "train").exists() else 0
    n_val_dst   = len(list((dst / "images" / "val").glob("*")))   if (dst / "images" / "val").exists()   else 0
    print(f"\nDataset now contains: {n_train_dst} train  {n_val_dst} val")
    print()
    print("Next step — edit dataset path and train:")
    print(f"  1. Set 'path' in training/data.yaml to:  {dst.resolve()}")
    print(f"  2. python training/train.py")

    # Check for low-count classes and warn
    low = [CLASS_NAMES[cid] for cid, cnt in dist.items() if cid < len(CLASS_NAMES) and cnt < 100]
    if low:
        print()
        print(f"WARNING: low annotation count for: {', '.join(low)}")
        print("  Collect and label more images for these classes before training.")


if __name__ == "__main__":
    main()

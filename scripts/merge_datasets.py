"""
Merge multiple datasets into a single training set.

Designed to combine the existing 140k-faces (StyleGAN) data with the
OpenRL/DeepFakeFace (diffusion + face-swap) data. After merging, the model
trains on a diverse mix of manipulation types.

The diverse-faces download script already writes DFF images into data/{split}/{label}/
with a "dff_" prefix, so they co-exist with existing 140k images. This script
handles the case where you want to manage the merge explicitly, or verify counts.

Usage:
  python scripts/merge_datasets.py                          # Show current counts
  python scripts/merge_datasets.py --balance                # Downsample to balance classes
  python scripts/merge_datasets.py --balance --target 8000  # Balance to 8K per class per split
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_by_source(split_dir: Path, label: str) -> dict[str, int]:
    """Count images grouped by source prefix (dff_inpainting_, dff_insight_, etc.)."""
    label_dir = split_dir / label
    if not label_dir.exists():
        return {}

    counts = {"140k": 0, "dff_inpainting": 0, "dff_insight": 0, "dff_text2img": 0, "dff_real": 0, "other": 0}
    for f in label_dir.iterdir():
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
            continue
        name = f.name.lower()
        matched = False
        for prefix in ["dff_inpainting_", "dff_insight_", "dff_text2img_", "dff_real_"]:
            if name.startswith(prefix):
                counts[prefix.rstrip("_")] = counts.get(prefix.rstrip("_"), 0) + 1
                matched = True
                break
        if not matched:
            counts["140k"] += 1
    return {k: v for k, v in counts.items() if v > 0}


def show_stats():
    """Display dataset composition statistics."""
    print("=" * 65)
    print("Dataset Composition")
    print("=" * 65)

    for split in ["train", "val", "test"]:
        split_dir = DATA_DIR / split
        if not split_dir.exists():
            continue
        print(f"\n  {split.upper()}")
        for label in ["real", "fake"]:
            label_dir = split_dir / label
            if not label_dir.exists():
                continue
            total = len([f for f in label_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
            sources = count_by_source(split_dir, label)
            print(f"    {label}: {total} total")
            for source, count in sorted(sources.items()):
                pct = 100 * count / total if total > 0 else 0
                print(f"      {source:>20}: {count:>6} ({pct:5.1f}%)")


def balance_classes(target_per_class: int | None = None):
    """Downsample the larger class to match the smaller one (or to target)."""
    print("\nBalancing classes...")
    for split in ["train", "val", "test"]:
        real_dir = DATA_DIR / split / "real"
        fake_dir = DATA_DIR / split / "fake"
        if not real_dir.exists() or not fake_dir.exists():
            continue

        real_imgs = sorted(f for f in real_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
        fake_imgs = sorted(f for f in fake_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)

        n_real, n_fake = len(real_imgs), len(fake_imgs)

        if target_per_class is None:
            target = min(n_real, n_fake)
        else:
            target = target_per_class

        print(f"\n  {split}: real={n_real}, fake={n_fake} → target={target}")

        random.seed(42)
        if n_real > target:
            to_remove = random.sample(real_imgs, n_real - target)
            for f in to_remove:
                f.unlink()
            print(f"    Removed {len(to_remove)} real images")
        if n_fake > target:
            to_remove = random.sample(fake_imgs, n_fake - target)
            for f in to_remove:
                f.unlink()
            print(f"    Removed {len(to_remove)} fake images")


def main():
    parser = argparse.ArgumentParser(
        description="Manage merged dataset composition",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--balance", action="store_true",
        help="Downsample larger class to match smaller (or --target)",
    )
    parser.add_argument(
        "--target", type=int, default=None,
        help="Target images per class per split (used with --balance)",
    )
    args = parser.parse_args()

    show_stats()

    if args.balance:
        balance_classes(target_per_class=args.target)
        print("\nAfter balancing:")
        show_stats()

    print("\nTo train on this dataset:")
    print("  python -m deepfake_detector.training.train --config deepfake_detector/configs/diverse_training.yaml")


if __name__ == "__main__":
    main()

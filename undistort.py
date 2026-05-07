#!/usr/bin/env python3
"""Batch fisheye undistortion CLI for dual-camera image sets.

Usage:
    python undistort.py [--input DIR] [--output DIR] [--dry-run]

Processes:
    {input}/top/   →  {output}/top/   (Lensa Depan  — front camera)
    {input}/bottom/ → {output}/bottom/ (Lensa Belakang — back camera)
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm
from PIL import Image

from calibrations import DEPAN_K, DEPAN_D, BELAKANG_K, BELAKANG_D
from undistorter import Undistorter


DEPAN = Undistorter(DEPAN_K, DEPAN_D, name="Depan")
BELAKANG = Undistorter(BELAKANG_K, BELAKANG_D, name="Belakang")

CAMERA_MAP = {"top": DEPAN, "bottom": BELAKANG}


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Undistort fisheye images from a dual-camera rig."
    )
    parser.add_argument(
        "--input",
        default="images_input",
        help="Input directory containing top/ and bottom/ subdirectories (default: images_input)",
    )
    parser.add_argument(
        "--output",
        default="images_output",
        help="Output directory for undistorted images (default: images_output)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report what would be processed without writing files",
    )
    return parser


def _find_images(directory: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in exts)


def main():
    args = _build_parser().parse_args()

    input_root = Path(args.input)
    output_root = Path(args.output)

    if not input_root.is_dir():
        print(f"Error: input directory not found: {input_root}", file=sys.stderr)
        sys.exit(1)

    total_images = 0
    any_errors = False

    for subdir_name, undistorter in CAMERA_MAP.items():
        src_dir = input_root / subdir_name
        if not src_dir.is_dir():
            print(f"Skipping {subdir_name}/ — directory not found")
            continue

        images = _find_images(src_dir)
        if not images:
            print(f"No images found in {src_dir}")
            continue

        dst_dir = output_root / subdir_name
        if not args.dry_run:
            dst_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{undistorter.name}] {len(images)} images → {dst_dir}/")

        for img_path in tqdm(images, desc=undistorter.name):
            if args.dry_run:
                total_images += 1
                continue

            try:
                arr = undistorter.undistort_path(str(img_path))
                out_path = dst_dir / img_path.name
                Image.fromarray(arr).save(out_path)
                total_images += 1
            except Exception as exc:
                print(f"\nError processing {img_path}: {exc}", file=sys.stderr)
                any_errors = True

    if args.dry_run:
        print(f"\nDry run complete. Would process {total_images} image(s).")
    else:
        print(f"\nDone. Processed {total_images} image(s).")

    if any_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()

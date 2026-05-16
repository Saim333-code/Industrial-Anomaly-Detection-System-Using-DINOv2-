"""
PHASE 1-A: RAW DATASET PREPROCESSING
------------------------------------
Usage (Colab / Cursor):

!python preprocess_dataset.py \
    --input_dir /content/drive/MyDrive/GeneralAD_Project/raw_dataset \
    --output_dir /content/drive/MyDrive/GeneralAD_Project/dataset_clean \
    --size 518

This script performs:
- corrupted image removal
- duplicate removal (hash + perceptual hashing)
- EXIF auto rotation
- resize to 518x518
- grayscale → RGB conversion
- light enhancement
- detailed JSON logs
"""

import argparse
from pathlib import Path
import shutil
from PIL import Image, ImageOps, ImageEnhance
import imagehash
import hashlib
import json
from tqdm import tqdm
import numpy as np

# ------------------------------------------
# UTIL: Check if image is corrupted
# ------------------------------------------
def is_corrupted(image_path):
    try:
        with Image.open(image_path) as img:
            img.verify()     # PIL verify
        return False
    except Exception:
        return True

# ------------------------------------------
# UTIL: Compute perceptual hash (phash)
# ------------------------------------------
def compute_hash(image_path):
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            return str(imagehash.phash(img))
    except Exception:
        return None

# ------------------------------------------
# UTIL: Compute SHA-256 for exact duplicates
# ------------------------------------------
def compute_sha256(image_path):
    try:
        with open(image_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return None

# ------------------------------------------
# UTIL: Apply preprocessing to a single image
# ------------------------------------------
def preprocess_image(img, size):
    # Ensure RGB
    img = img.convert("RGB")

    # Auto-rotate based on EXIF
    img = ImageOps.exif_transpose(img)

    # Resize to target resolution
    img = img.resize((size, size), Image.BICUBIC)

    # Light enhancement (optional)
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.05)

    return img

# ------------------------------------------
# MAIN PIPELINE
# ------------------------------------------
def process_dataset(input_dir, output_dir, size):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "total_images": 0,
        "corrupted_removed": 0,
        "exact_duplicates_removed": 0,
        "perceptual_duplicates_removed": 0,
        "processed_images": 0,
        "subfolders": {},
    }

    # For duplicate detection
    sha256_set = {}  # maps hash -> image path
    phash_set = {}   # maps phash -> image path

    # Recursively find images
    image_paths = [p for p in input_dir.rglob("*") 
                   if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]]

    stats["total_images"] = len(image_paths)

    for img_path in tqdm(image_paths, desc="Processing images"):
        relative_path = img_path.relative_to(input_dir)
        out_path = output_dir / relative_path

        out_path.parent.mkdir(parents=True, exist_ok=True)

        # ---------------------------------------------------
        # 1. Corruption check
        # ---------------------------------------------------
        if is_corrupted(img_path):
            stats["corrupted_removed"] += 1
            continue

        # ---------------------------------------------------
        # 2. Exact duplicate detection (SHA-256)
        # ---------------------------------------------------
        sha = compute_sha256(img_path)
        if sha in sha256_set:
            stats["exact_duplicates_removed"] += 1
            continue
        sha256_set[sha] = str(img_path)

        # ---------------------------------------------------
        # 3. Perceptual duplicate detection (pHash)
        # ---------------------------------------------------
        p_hash = compute_hash(img_path)
        if p_hash in phash_set:
            stats["perceptual_duplicates_removed"] += 1
            continue
        phash_set[p_hash] = str(img_path)

        # ---------------------------------------------------
        # 4. Load and preprocess the image
        # ---------------------------------------------------
        try:
            with Image.open(img_path) as img:
                cleaned = preprocess_image(img, size)
                cleaned.save(out_path)
        except Exception:
            stats["corrupted_removed"] += 1
            continue

        stats["processed_images"] += 1

        # Track per-subfolder counts
        subfolder = relative_path.parent.as_posix()
        stats["subfolders"].setdefault(subfolder, 0)
        stats["subfolders"][subfolder] += 1

    # ---------------------------------------------------
    # Save logs
    # ---------------------------------------------------
    log_path = output_dir / "preprocess_log.json"
    with open(log_path, "w") as f:
        json.dump(stats, f, indent=4)

    print("\n✨ PREPROCESSING COMPLETE!")
    print(f"Clean dataset saved to: {output_dir}")
    print(f"Detailed log saved to: {log_path}")

# ------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to raw_dataset/")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to dataset_clean/")
    parser.add_argument("--size", type=int, default=518,
                        help="Resize final images to NxN")
    args = parser.parse_args()

    process_dataset(args.input_dir, args.output_dir, args.size)

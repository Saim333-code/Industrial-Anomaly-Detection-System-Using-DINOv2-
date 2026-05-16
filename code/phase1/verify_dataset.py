"""
PHASE 1-A: DATASET VERIFICATION
--------------------------------
Usage:
    python verify_dataset.py --dataset_dir dataset_clean/

This script checks:
- Class counts per split
- Image dimensions and statistics
- File format distribution
- Basic dataset health metrics
"""

import argparse
from pathlib import Path
from PIL import Image
import json
from collections import defaultdict
from tqdm import tqdm
import numpy as np

def verify_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    
    stats = {
        "splits": {},
        "total_images": 0,
        "image_sizes": [],
        "formats": defaultdict(int),
        "errors": []
    }
    
    # Find all image files
    image_paths = list(dataset_dir.rglob("*"))
    image_paths = [p for p in image_paths 
                   if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]]
    
    print(f"Found {len(image_paths)} images")
    
    for img_path in tqdm(image_paths, desc="Verifying images"):
        relative_path = img_path.relative_to(dataset_dir)
        parts = relative_path.parts
        
        # Determine split and class
        if len(parts) >= 2:
            split = parts[0]
            class_name = parts[1] if len(parts) > 1 else "unknown"
        else:
            split = "unknown"
            class_name = "unknown"
        
        # Initialize split stats
        if split not in stats["splits"]:
            stats["splits"][split] = {"classes": defaultdict(int), "total": 0}
        
        stats["splits"][split]["classes"][class_name] += 1
        stats["splits"][split]["total"] += 1
        stats["total_images"] += 1
        
        # Check image properties
        try:
            with Image.open(img_path) as img:
                stats["formats"][img.format] += 1
                stats["image_sizes"].append(img.size)
        except Exception as e:
            stats["errors"].append({
                "path": str(img_path),
                "error": str(e)
            })
    
    # Compute size statistics
    if stats["image_sizes"]:
        sizes_array = np.array(stats["image_sizes"])
        stats["size_stats"] = {
            "width": {
                "mean": float(np.mean(sizes_array[:, 0])),
                "std": float(np.std(sizes_array[:, 0])),
                "min": int(np.min(sizes_array[:, 0])),
                "max": int(np.max(sizes_array[:, 0]))
            },
            "height": {
                "mean": float(np.mean(sizes_array[:, 1])),
                "std": float(np.std(sizes_array[:, 1])),
                "min": int(np.min(sizes_array[:, 1])),
                "max": int(np.max(sizes_array[:, 1]))
            }
        }
    
    # Print summary
    print("\n" + "="*60)
    print("DATASET VERIFICATION SUMMARY")
    print("="*60)
    print(f"\nTotal Images: {stats['total_images']}")
    print(f"Errors: {len(stats['errors'])}")
    
    print("\n--- Splits & Classes ---")
    for split, split_stats in stats["splits"].items():
        print(f"\n{split.upper()}:")
        print(f"  Total: {split_stats['total']}")
        for class_name, count in split_stats["classes"].items():
            print(f"    {class_name}: {count}")
    
    if stats["image_sizes"]:
        print("\n--- Image Size Statistics ---")
        print(f"Width:  {stats['size_stats']['width']['mean']:.1f} ± {stats['size_stats']['width']['std']:.1f} "
              f"(min: {stats['size_stats']['width']['min']}, max: {stats['size_stats']['width']['max']})")
        print(f"Height: {stats['size_stats']['height']['mean']:.1f} ± {stats['size_stats']['height']['std']:.1f} "
              f"(min: {stats['size_stats']['height']['min']}, max: {stats['size_stats']['height']['max']})")
    
    print("\n--- File Formats ---")
    for fmt, count in stats["formats"].items():
        print(f"  {fmt}: {count}")
    
    if stats["errors"]:
        print(f"\n--- Errors ({len(stats['errors'])}) ---")
        for err in stats["errors"][:10]:  # Show first 10
            print(f"  {err['path']}: {err['error']}")
        if len(stats["errors"]) > 10:
            print(f"  ... and {len(stats['errors']) - 10} more")
    
    # Save detailed report
    report_path = dataset_dir / "verification_report.json"
    with open(report_path, "w") as f:
        json.dump(stats, f, indent=4)
    
    print(f"\n✨ Detailed report saved to: {report_path}")
    return stats

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to dataset_clean/ or raw_dataset/")
    args = parser.parse_args()
    
    verify_dataset(args.dataset_dir)


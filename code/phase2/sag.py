"""
PHASE 2: SELF-SUPERVISED ANOMALY GENERATOR (SAG)
-------------------------------------------------
Generates synthetic anomaly patches for training the discriminator.

Usage:
    python sag.py \
        --features_dir features/train/ \
        --output_dir features/train_synthetic/ \
        --num_anomalies 1000 \
        --patch_mix_ratio 0.3
"""

import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm
import json
import random

def load_features(features_dir):
    """Load all feature files from directory."""
    features_dir = Path(features_dir)
    feature_files = list(features_dir.rglob("*.npz"))
    
    features_dict = {}
    for feat_file in tqdm(feature_files, desc="Loading features"):
        try:
            data = np.load(feat_file)
            features = data["features"]  # [num_patches, embed_dim]
            features_dict[str(feat_file)] = features
        except Exception as e:
            print(f"Error loading {feat_file}: {e}")
            continue
    
    return features_dict

def generate_synthetic_anomaly(normal_features_dict, patch_mix_ratio=0.3, noise_level=0.1):
    """
    Generate a synthetic anomaly by mixing patches from different images.
    
    Args:
        normal_features_dict: Dict of {path: features} for normal images
        patch_mix_ratio: Ratio of patches to replace with foreign patches
        noise_level: Amount of noise to add
    
    Returns:
        synthetic_features: [num_patches, embed_dim] synthetic anomaly features
    """
    # Select a base image
    base_path = random.choice(list(normal_features_dict.keys()))
    base_features = normal_features_dict[base_path].copy()
    
    num_patches = base_features.shape[0]
    num_patches_to_replace = int(num_patches * patch_mix_ratio)
    
    # Select patches to replace
    patch_indices = random.sample(range(num_patches), num_patches_to_replace)
    
    # Select a foreign image (different from base)
    foreign_paths = [p for p in normal_features_dict.keys() if p != base_path]
    if not foreign_paths:
        # If only one image, use it anyway
        foreign_paths = [base_path]
    
    foreign_path = random.choice(foreign_paths)
    foreign_features = normal_features_dict[foreign_path]
    
    # Replace selected patches with foreign patches
    for idx in patch_indices:
        # Select a random patch from foreign image
        foreign_patch_idx = random.randint(0, foreign_features.shape[0] - 1)
        base_features[idx] = foreign_features[foreign_patch_idx]
    
    # Add noise
    noise = np.random.normal(0, noise_level, base_features.shape)
    synthetic_features = base_features + noise
    
    return synthetic_features

def generate_anomalies(features_dir, output_dir, num_anomalies, patch_mix_ratio, noise_level):
    """Generate synthetic anomalies and save them."""
    features_dir = Path(features_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading normal features...")
    normal_features = load_features(features_dir)
    
    if len(normal_features) == 0:
        raise ValueError("No features found in input directory!")
    
    print(f"Loaded {len(normal_features)} normal feature files")
    print(f"Generating {num_anomalies} synthetic anomalies...")
    
    stats = {
        "num_normal_images": len(normal_features),
        "num_anomalies_generated": 0,
        "patch_mix_ratio": patch_mix_ratio,
        "noise_level": noise_level
    }
    
    for i in tqdm(range(num_anomalies), desc="Generating anomalies"):
        # Generate synthetic anomaly
        synthetic_features = generate_synthetic_anomaly(
            normal_features,
            patch_mix_ratio=patch_mix_ratio,
            noise_level=noise_level
        )
        
        # Save synthetic anomaly
        output_path = output_dir / f"synthetic_anomaly_{i:06d}.npz"
        np.savez_compressed(
            output_path,
            features=synthetic_features,
            is_synthetic=True,
            num_patches=synthetic_features.shape[0],
            embed_dim=synthetic_features.shape[1]
        )
        
        stats["num_anomalies_generated"] += 1
    
    # Save statistics
    log_path = output_dir / "sag_log.json"
    with open(log_path, "w") as f:
        json.dump(stats, f, indent=4)
    
    print(f"\n✨ Generated {num_anomalies} synthetic anomalies!")
    print(f"Saved to: {output_dir}")
    print(f"Log saved to: {log_path}")
    
    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir", type=str, required=True,
                        help="Path to features/train/ (normal features)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to save synthetic anomalies")
    parser.add_argument("--num_anomalies", type=int, default=1000,
                        help="Number of synthetic anomalies to generate")
    parser.add_argument("--patch_mix_ratio", type=float, default=0.3,
                        help="Ratio of patches to replace (0.0-1.0)")
    parser.add_argument("--noise_level", type=float, default=0.1,
                        help="Standard deviation of noise to add")
    
    args = parser.parse_args()
    
    generate_anomalies(
        args.features_dir,
        args.output_dir,
        args.num_anomalies,
        args.patch_mix_ratio,
        args.noise_level
    )

if __name__ == "__main__":
    main()


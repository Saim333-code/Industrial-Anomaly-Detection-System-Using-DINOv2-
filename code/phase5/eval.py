"""
PHASE 5: EVALUATION
-------------------
Evaluation script for computing AUROC, generating heatmaps, and overlays.

Usage:
    python eval.py \
        --checkpoint checkpoints/best_model.pth \
        --features_dir features/test/ \
        --output_dir results/ \
        --model_config configs/model_config.json
"""

import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
import sys

sys.path.append(str(Path(__file__).parent.parent))

from phase3.discriminator import create_discriminator
from phase3.dataset_loader import FeatureDataset, collate_fn
from torch.utils.data import DataLoader
from phase5.heatmap_utils import (
    patch_scores_to_heatmap,
    normalize_heatmap,
    overlay_heatmap,
    save_heatmap
)
from PIL import Image

class Evaluator:
    def __init__(self, checkpoint_path, model_config_path, device=None):
        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Load model config
        with open(model_config_path, "r") as f:
            self.model_config = json.load(f)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Create model
        embed_dim = self.model_config["dinov2"]["embed_dim"]
        self.model = create_discriminator(
            model_type="cross_patch",
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=2,
            dropout=0.1
        ).to(self.device)
        
        # Load weights
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        
        print(f"✓ Loaded model from {checkpoint_path}")
    
    def evaluate_dataset(self, features_dir, output_dir, generate_heatmaps=True):
        """
        Evaluate on test dataset.
        
        Args:
            features_dir: Path to test features
            output_dir: Path to save results
            generate_heatmaps: Whether to generate heatmaps
        """
        features_dir = Path(features_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create dataset
        normal_dir = features_dir / "normal"
        anomaly_dir = features_dir / "anomaly"
        
        # Load normal and anomaly features
        normal_files = sorted(list(normal_dir.rglob("*.npz"))) if normal_dir.exists() else []
        anomaly_files = sorted(list(anomaly_dir.rglob("*.npz"))) if anomaly_dir.exists() else []
        
        all_files = normal_files + anomaly_files
        all_labels = [0] * len(normal_files) + [1] * len(anomaly_files)
        
        print(f"Found {len(normal_files)} normal samples")
        print(f"Found {len(anomaly_files)} anomaly samples")
        
        # Evaluate
        image_scores_list = []
        patch_scores_list = []
        labels_list = []
        file_paths_list = []
        
        with torch.no_grad():
            for feat_file, label in tqdm(zip(all_files, all_labels), total=len(all_files), desc="Evaluating"):
                try:
                    # Load features
                    data = np.load(feat_file)
                    features = data["features"]
                    features = torch.FloatTensor(features).unsqueeze(0).to(self.device)
                    
                    # Forward pass
                    patch_scores, image_score = self.model(features)
                    
                    # Store results
                    image_scores_list.append(image_score.item())
                    patch_scores_list.append(patch_scores.cpu().numpy()[0])
                    labels_list.append(label)
                    file_paths_list.append(str(feat_file))
                
                except Exception as e:
                    print(f"Error evaluating {feat_file}: {e}")
                    continue
        
        # Convert to numpy
        image_scores = np.array(image_scores_list)
        labels = np.array(labels_list)
        
        # Compute AUROC
        if len(np.unique(labels)) > 1:
            auroc = roc_auc_score(labels, image_scores)
            print(f"\nImage-level AUROC: {auroc:.4f}")
            
            # Compute ROC curve
            fpr, tpr, thresholds = roc_curve(labels, image_scores)
            
            # Save metrics
            metrics = {
                "auroc": float(auroc),
                "num_normal": int(np.sum(labels == 0)),
                "num_anomaly": int(np.sum(labels == 1)),
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "thresholds": thresholds.tolist()
            }
        else:
            print("Warning: Only one class found, cannot compute AUROC")
            metrics = {
                "auroc": None,
                "num_normal": int(np.sum(labels == 0)),
                "num_anomaly": int(np.sum(labels == 1))
            }
        
        # Save metrics
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        print(f"✓ Metrics saved to {metrics_path}")
        
        # Generate heatmaps if requested
        if generate_heatmaps:
            self.generate_heatmaps(
                patch_scores_list,
                file_paths_list,
                labels_list,
                output_dir
            )
        
        return metrics, image_scores, labels
    
    def generate_heatmaps(self, patch_scores_list, file_paths_list, labels_list, output_dir):
        """Generate and save heatmaps."""
        heatmap_dir = output_dir / "heatmaps"
        overlay_dir = output_dir / "overlays"
        heatmap_dir.mkdir(parents=True, exist_ok=True)
        overlay_dir.mkdir(parents=True, exist_ok=True)
        
        image_size = 518
        patch_size = self.model_config["dinov2"]["patch_size"]
        
        print("\nGenerating heatmaps...")
        
        for i, (patch_scores, feat_path, label) in tqdm(
            enumerate(zip(patch_scores_list, file_paths_list, labels_list)),
            total=len(patch_scores_list),
            desc="Generating heatmaps"
        ):
            try:
                # Convert patch scores to heatmap
                heatmap = patch_scores_to_heatmap(
                    patch_scores,
                    image_size=image_size,
                    patch_size=patch_size
                )
                
                # Save heatmap
                feat_file = Path(feat_path)
                heatmap_filename = f"{feat_file.stem}_heatmap.png"
                heatmap_path = heatmap_dir / heatmap_filename
                save_heatmap(heatmap, heatmap_path, colormap="jet")
                
                # Try to load original image and create overlay
                # Extract image path from feature file path
                # Assuming features/test/normal/xxx.npz -> dataset_clean/test/normal/xxx.jpg
                relative_path = feat_file.relative_to(feat_file.parents[2])
                image_path = Path("dataset_clean") / relative_path.parent / (feat_file.stem + ".jpg")
                
                if image_path.exists():
                    try:
                        image = Image.open(image_path).convert("RGB")
                        image = image.resize((image_size, image_size))
                        
                        overlay = overlay_heatmap(image, heatmap, alpha=0.5, colormap="jet")
                        
                        overlay_filename = f"{feat_file.stem}_overlay.png"
                        overlay_path = overlay_dir / overlay_filename
                        overlay.save(overlay_path)
                    except Exception as e:
                        print(f"Error creating overlay for {feat_path}: {e}")
            
            except Exception as e:
                print(f"Error generating heatmap for {feat_path}: {e}")
                continue
        
        print(f"✓ Heatmaps saved to {heatmap_dir}")
        print(f"✓ Overlays saved to {overlay_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--features_dir", type=str, required=True,
                        help="Path to test features directory")
    parser.add_argument("--output_dir", type=str, default="results/",
                        help="Path to save results")
    parser.add_argument("--model_config", type=str, required=True,
                        help="Path to model_config.json")
    parser.add_argument("--generate_heatmaps", action="store_true", default=True,
                        help="Generate heatmaps and overlays")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu). Auto-detect if not specified")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = Evaluator(
        checkpoint_path=args.checkpoint,
        model_config_path=args.model_config,
        device=args.device
    )
    
    # Evaluate
    metrics, scores, labels = evaluator.evaluate_dataset(
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        generate_heatmaps=args.generate_heatmaps
    )
    
    print("\n✨ Evaluation complete!")

if __name__ == "__main__":
    main()


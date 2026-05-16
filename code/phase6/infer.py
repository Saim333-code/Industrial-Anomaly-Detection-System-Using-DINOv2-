"""
PHASE 6: SINGLE-IMAGE INFERENCE
--------------------------------
Inference script for single image anomaly detection.

Usage:
    python infer.py \
        --image path/to/image.jpg \
        --checkpoint checkpoints/best_model.pth \
        --model_config configs/model_config.json \
        --output_dir results/inference/
"""

import argparse
import json
from pathlib import Path
import torch
import numpy as np
from PIL import Image
import sys

sys.path.append(str(Path(__file__).parent.parent))

from phase3.discriminator import create_discriminator
from phase5.heatmap_utils import (
    patch_scores_to_heatmap,
    normalize_heatmap,
    overlay_heatmap,
    save_heatmap
)
from transformers import AutoImageProcessor, AutoModel

class InferenceEngine:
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
        
        # Load DINOv2 for feature extraction
        model_name = self.model_config["dinov2"]["model_name"]
        print(f"Loading DINOv2 model: {model_name}")
        self.dinov2_processor = AutoImageProcessor.from_pretrained(f"facebook/{model_name}")
        self.dinov2_model = AutoModel.from_pretrained(f"facebook/{model_name}")
        self.dinov2_model = self.dinov2_model.to(self.device)
        self.dinov2_model.eval()
        
        # Load discriminator checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Create discriminator model
        embed_dim = self.model_config["dinov2"]["embed_dim"]
        self.discriminator = create_discriminator(
            model_type="cross_patch",
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=2,
            dropout=0.1
        ).to(self.device)
        
        # Load weights
        self.discriminator.load_state_dict(checkpoint["model_state_dict"])
        self.discriminator.eval()
        
        print(f"✓ Loaded discriminator from {checkpoint_path}")
    
    def extract_features(self, image_path):
        """Extract DINOv2 features from image."""
        image_size = self.model_config["dinov2"]["image_size"]
        
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image = image.resize((image_size, image_size))
        
        # Process with DINOv2
        inputs = self.dinov2_processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        
        # Extract features
        with torch.no_grad():
            outputs = self.dinov2_model(pixel_values)
            # Get patch tokens (excluding CLS token)
            patch_features = outputs.last_hidden_state[:, 1:, :]  # [1, num_patches, embed_dim]
        
        return patch_features.cpu().numpy()[0]  # [num_patches, embed_dim]
    
    def predict(self, image_path):
        """
        Predict anomaly score for a single image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            image_score: Image-level anomaly score
            patch_scores: Patch-level anomaly scores
            heatmap: Pixel-level heatmap
        """
        # Extract features
        features = self.extract_features(image_path)
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            patch_scores, image_score = self.discriminator(features_tensor)
            patch_scores = patch_scores.cpu().numpy()[0]
            image_score = image_score.item()
        
        # Generate heatmap
        image_size = self.model_config["dinov2"]["image_size"]
        patch_size = self.model_config["dinov2"]["patch_size"]
        heatmap = patch_scores_to_heatmap(
            patch_scores,
            image_size=image_size,
            patch_size=patch_size
        )
        
        return image_score, patch_scores, heatmap
    
    def predict_and_visualize(self, image_path, output_dir):
        """
        Predict and save visualization results.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save results
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Processing: {image_path}")
        
        # Predict
        image_score, patch_scores, heatmap = self.predict(image_path)
        
        # Load original image
        image_size = self.model_config["dinov2"]["image_size"]
        image = Image.open(image_path).convert("RGB")
        image = image.resize((image_size, image_size))
        
        # Save heatmap
        heatmap_path = output_dir / f"{image_path.stem}_heatmap.png"
        save_heatmap(heatmap, heatmap_path, colormap="jet")
        
        # Save overlay
        overlay = overlay_heatmap(image, heatmap, alpha=0.5, colormap="jet")
        overlay_path = output_dir / f"{image_path.stem}_overlay.png"
        overlay.save(overlay_path)
        
        # Print results
        print(f"\nResults:")
        print(f"  Image-level anomaly score: {image_score:.4f}")
        print(f"  Prediction: {'Anomaly' if image_score > 0.5 else 'Normal'}")
        print(f"  Heatmap saved to: {heatmap_path}")
        print(f"  Overlay saved to: {overlay_path}")
        
        return {
            "image_score": image_score,
            "prediction": "Anomaly" if image_score > 0.5 else "Normal",
            "heatmap_path": str(heatmap_path),
            "overlay_path": str(overlay_path)
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--model_config", type=str, required=True,
                        help="Path to model_config.json")
    parser.add_argument("--output_dir", type=str, default="results/inference/",
                        help="Directory to save results")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu). Auto-detect if not specified")
    
    args = parser.parse_args()
    
    # Create inference engine
    engine = InferenceEngine(
        checkpoint_path=args.checkpoint,
        model_config_path=args.model_config,
        device=args.device
    )
    
    # Predict and visualize
    results = engine.predict_and_visualize(
        image_path=args.image,
        output_dir=args.output_dir
    )
    
    print("\n✨ Inference complete!")

if __name__ == "__main__":
    main()


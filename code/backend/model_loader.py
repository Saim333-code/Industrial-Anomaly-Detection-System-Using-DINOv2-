"""
BACKEND: MODEL LOADER
---------------------
Loads trained discriminator model and DINOv2 for inference.
"""

import torch
import json
from pathlib import Path
from transformers import AutoImageProcessor, AutoModel
import sys

sys.path.append(str(Path(__file__).parent.parent))

from phase3.discriminator import create_discriminator

class ModelLoader:
    def __init__(self, checkpoint_path, model_config_path, device=None):
        """
        Initialize model loader.
        
        Args:
            checkpoint_path: Path to discriminator checkpoint
            model_config_path: Path to model config JSON
            device: Device to use (cuda/cpu)
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Load model config
        with open(model_config_path, "r") as f:
            self.model_config = json.load(f)
        
        # Load DINOv2
        model_name = self.model_config["dinov2"]["model_name"]
        self.dinov2_processor = AutoImageProcessor.from_pretrained(f"facebook/{model_name}")
        self.dinov2_model = AutoModel.from_pretrained(f"facebook/{model_name}")
        self.dinov2_model = self.dinov2_model.to(self.device)
        self.dinov2_model.eval()
        
        # Load discriminator
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        embed_dim = self.model_config["dinov2"]["embed_dim"]
        
        self.discriminator = create_discriminator(
            model_type="cross_patch",
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=2,
            dropout=0.1
        ).to(self.device)
        
        self.discriminator.load_state_dict(checkpoint["model_state_dict"])
        self.discriminator.eval()
        
        print(f"✓ Models loaded on {self.device}")
    
    def extract_features(self, image):
        """
        Extract DINOv2 features from PIL Image.
        
        Args:
            image: PIL Image
        
        Returns:
            features: [num_patches, embed_dim] numpy array
        """
        image_size = self.model_config["dinov2"]["image_size"]
        image = image.resize((image_size, image_size))
        
        inputs = self.dinov2_processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        
        with torch.no_grad():
            outputs = self.dinov2_model(pixel_values)
            patch_features = outputs.last_hidden_state[:, 1:, :]
        
        return patch_features.cpu().numpy()[0]
    
    def predict(self, features):
        """
        Predict anomaly scores from features.
        
        Args:
            features: [num_patches, embed_dim] numpy array
        
        Returns:
            image_score: Image-level anomaly score
            patch_scores: [num_patches] patch-level scores
        """
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            patch_scores, image_score = self.discriminator(features_tensor)
            patch_scores = patch_scores.cpu().numpy()[0]
            image_score = image_score.item()
        
        return image_score, patch_scores


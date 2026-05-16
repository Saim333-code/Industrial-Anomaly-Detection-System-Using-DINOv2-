"""
PHASE 3: CROSS-PATCH DISCRIMINATOR
-----------------------------------
Discriminator network that classifies patches as normal or anomalous.

Architecture:
- Input: Patch features [batch, num_patches, embed_dim]
- Cross-patch attention mechanism
- Output: Patch-level scores [batch, num_patches] and image-level score [batch]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossPatchDiscriminator(nn.Module):
    """
    Discriminator that uses cross-patch attention to detect anomalies.
    """
    def __init__(self, embed_dim=768, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Multi-head self-attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(embed_dim) for _ in range(num_layers)
        ])
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )
        
        # Patch-level classifier
        self.patch_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
        )
        
        # Image-level aggregator
        self.image_aggregator = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
        )
    
    def forward(self, patch_features):
        """
        Args:
            patch_features: [batch, num_patches, embed_dim]
        
        Returns:
            patch_scores: [batch, num_patches] - anomaly scores per patch
            image_scores: [batch] - anomaly scores per image
        """
        x = patch_features
        
        # Apply attention layers
        for attn, norm in zip(self.attention_layers, self.layer_norms):
            # Self-attention
            attn_out, _ = attn(x, x, x)
            x = norm(x + attn_out)
            
            # Feed-forward
            ffn_out = self.ffn(x)
            x = norm(x + ffn_out)
        
        # Patch-level classification
        patch_scores = self.patch_classifier(x).squeeze(-1)  # [batch, num_patches]
        
        # Image-level aggregation (mean pooling + MLP)
        image_features = x.mean(dim=1)  # [batch, embed_dim]
        image_scores = self.image_aggregator(image_features).squeeze(-1)  # [batch]
        
        return patch_scores, image_scores

class SimpleDiscriminator(nn.Module):
    """
    Simpler discriminator without attention (faster training).
    """
    def __init__(self, embed_dim=768, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Patch-level encoder
        self.patch_encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Patch classifier
        self.patch_classifier = nn.Linear(hidden_dim // 2, 1)
        
        # Image-level aggregator
        self.image_aggregator = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 4, 1)
        )
    
    def forward(self, patch_features):
        """
        Args:
            patch_features: [batch, num_patches, embed_dim]
        
        Returns:
            patch_scores: [batch, num_patches]
            image_scores: [batch]
        """
        # Encode patches
        encoded = self.patch_encoder(patch_features)  # [batch, num_patches, hidden_dim//2]
        
        # Patch-level scores
        patch_scores = self.patch_classifier(encoded).squeeze(-1)  # [batch, num_patches]
        
        # Image-level: mean pool + aggregate
        image_features = encoded.mean(dim=1)  # [batch, hidden_dim//2]
        image_scores = self.image_aggregator(image_features).squeeze(-1)  # [batch]
        
        return patch_scores, image_scores

def create_discriminator(model_type="cross_patch", **kwargs):
    """
    Factory function to create discriminator.
    
    Args:
        model_type: "cross_patch" or "simple"
        **kwargs: Model-specific arguments
    """
    if model_type == "cross_patch":
        return CrossPatchDiscriminator(**kwargs)
    elif model_type == "simple":
        return SimpleDiscriminator(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

if __name__ == "__main__":
    # Test the discriminator
    batch_size = 4
    num_patches = 37 * 37  # For 518x518 image with patch_size=14
    embed_dim = 768
    
    # Create model
    model = CrossPatchDiscriminator(embed_dim=embed_dim)
    
    # Test forward pass
    dummy_input = torch.randn(batch_size, num_patches, embed_dim)
    patch_scores, image_scores = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Patch scores shape: {patch_scores.shape}")
    print(f"Image scores shape: {image_scores.shape}")
    print("✓ Model test passed!")


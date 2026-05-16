"""
BACKEND UTILS: HEATMAP
----------------------
Heatmap generation utilities for API.
"""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

def patch_scores_to_heatmap(patch_scores, image_size=518, patch_size=14):
    """
    Convert patch scores to pixel-level heatmap.
    
    Args:
        patch_scores: [num_patches] patch scores
        image_size: Image size
        patch_size: Patch size
    
    Returns:
        heatmap: [image_size, image_size] heatmap
    """
    num_patches_per_dim = image_size // patch_size
    
    # Reshape to grid
    patch_grid = patch_scores.reshape(num_patches_per_dim, num_patches_per_dim)
    
    # Upsample
    patch_tensor = torch.FloatTensor(patch_grid).unsqueeze(0).unsqueeze(0)
    heatmap_tensor = F.interpolate(
        patch_tensor,
        size=(image_size, image_size),
        mode='bilinear',
        align_corners=False
    )
    
    heatmap = heatmap_tensor.squeeze().numpy()
    return heatmap

def normalize_heatmap(heatmap):
    """Normalize heatmap to [0, 1]."""
    h_min = heatmap.min()
    h_max = heatmap.max()
    if h_max - h_min > 1e-6:
        return (heatmap - h_min) / (h_max - h_min)
    else:
        return np.zeros_like(heatmap)


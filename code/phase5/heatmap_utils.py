"""
PHASE 5: HEATMAP UTILITIES
---------------------------
Utilities for generating pixel-level anomaly heatmaps from patch scores.
"""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from pathlib import Path

def patch_scores_to_heatmap(patch_scores, image_size=518, patch_size=14):
    """
    Convert patch-level scores to pixel-level heatmap.
    
    Args:
        patch_scores: [num_patches] - anomaly scores for each patch
        image_size: Original image size (assumed square)
        patch_size: Size of each patch
    
    Returns:
        heatmap: [image_size, image_size] - pixel-level heatmap
    """
    # Calculate number of patches per dimension
    num_patches_per_dim = image_size // patch_size
    
    # Reshape patch scores to 2D grid
    patch_grid = patch_scores.reshape(num_patches_per_dim, num_patches_per_dim)
    
    # Upsample to image size using bilinear interpolation
    # Convert to tensor for interpolation
    patch_tensor = torch.FloatTensor(patch_grid).unsqueeze(0).unsqueeze(0)
    
    # Upsample
    heatmap_tensor = F.interpolate(
        patch_tensor,
        size=(image_size, image_size),
        mode='bilinear',
        align_corners=False
    )
    
    # Convert back to numpy
    heatmap = heatmap_tensor.squeeze().numpy()
    
    return heatmap

def normalize_heatmap(heatmap, method="minmax"):
    """
    Normalize heatmap to [0, 1] range.
    
    Args:
        heatmap: [H, W] heatmap array
        method: "minmax" or "sigmoid"
    
    Returns:
        normalized_heatmap: [H, W] normalized heatmap
    """
    if method == "minmax":
        h_min = heatmap.min()
        h_max = heatmap.max()
        if h_max - h_min > 1e-6:
            normalized = (heatmap - h_min) / (h_max - h_min)
        else:
            normalized = np.zeros_like(heatmap)
    elif method == "sigmoid":
        normalized = 1 / (1 + np.exp(-heatmap))
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized

def overlay_heatmap(image, heatmap, alpha=0.5, colormap="jet"):
    """
    Overlay heatmap on original image.
    
    Args:
        image: PIL Image or numpy array [H, W, 3]
        heatmap: [H, W] heatmap array
        alpha: Transparency of heatmap overlay
        colormap: Colormap name ("jet", "hot", "viridis")
    
    Returns:
        overlay: PIL Image with heatmap overlay
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    # Convert image to numpy if PIL
    if isinstance(image, Image.Image):
        img_array = np.array(image)
    else:
        img_array = image.copy()
    
    # Normalize image to [0, 1]
    if img_array.max() > 1.0:
        img_array = img_array.astype(np.float32) / 255.0
    
    # Normalize heatmap
    heatmap_norm = normalize_heatmap(heatmap, method="minmax")
    
    # Apply colormap
    if colormap == "jet":
        cmap = cm.jet
    elif colormap == "hot":
        cmap = cm.hot
    elif colormap == "viridis":
        cmap = cm.viridis
    else:
        cmap = cm.jet
    
    heatmap_colored = cmap(heatmap_norm)[:, :, :3]  # Remove alpha channel
    
    # Blend
    overlay = (1 - alpha) * img_array + alpha * heatmap_colored
    
    # Convert back to PIL
    overlay = (overlay * 255).astype(np.uint8)
    overlay_image = Image.fromarray(overlay)
    
    return overlay_image

def save_heatmap(heatmap, output_path, colormap="jet"):
    """
    Save heatmap as image file.
    
    Args:
        heatmap: [H, W] heatmap array
        output_path: Path to save heatmap
        colormap: Colormap name
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    
    # Normalize
    heatmap_norm = normalize_heatmap(heatmap, method="minmax")
    
    # Apply colormap
    if colormap == "jet":
        cmap = cm.jet
    elif colormap == "hot":
        cmap = cm.hot
    elif colormap == "viridis":
        cmap = cm.viridis
    else:
        cmap = cm.jet
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(heatmap_norm, cmap=cmap, interpolation='bilinear')
    ax.axis('off')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close()

def compute_patch_coordinates(patch_idx, image_size=518, patch_size=14):
    """
    Compute pixel coordinates for a patch.
    
    Args:
        patch_idx: Linear patch index
        image_size: Image size
        patch_size: Patch size
    
    Returns:
        (x_min, y_min, x_max, y_max): Patch bounding box
    """
    num_patches_per_dim = image_size // patch_size
    row = patch_idx // num_patches_per_dim
    col = patch_idx % num_patches_per_dim
    
    x_min = col * patch_size
    y_min = row * patch_size
    x_max = x_min + patch_size
    y_max = y_min + patch_size
    
    return (x_min, y_min, x_max, y_max)

def get_top_anomalous_patches(patch_scores, top_k=10):
    """
    Get indices of top-k most anomalous patches.
    
    Args:
        patch_scores: [num_patches] patch scores
        top_k: Number of top patches to return
    
    Returns:
        top_indices: Indices of top-k patches
        top_scores: Scores of top-k patches
    """
    top_indices = np.argsort(patch_scores)[-top_k:][::-1]
    top_scores = patch_scores[top_indices]
    
    return top_indices, top_scores

if __name__ == "__main__":
    # Test heatmap generation
    num_patches = 37 * 37  # For 518x518 with patch_size=14
    patch_scores = np.random.randn(num_patches)
    
    heatmap = patch_scores_to_heatmap(patch_scores, image_size=518, patch_size=14)
    print(f"Heatmap shape: {heatmap.shape}")
    print(f"Heatmap range: [{heatmap.min():.4f}, {heatmap.max():.4f}]")
    
    # Test normalization
    heatmap_norm = normalize_heatmap(heatmap)
    print(f"Normalized range: [{heatmap_norm.min():.4f}, {heatmap_norm.max():.4f}]")
    
    print("✓ Heatmap utilities test passed!")


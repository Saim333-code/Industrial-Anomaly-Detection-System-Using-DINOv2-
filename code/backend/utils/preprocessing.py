"""
BACKEND UTILS: PREPROCESSING
----------------------------
Image preprocessing utilities for API.
"""

from PIL import Image, ImageOps, ImageEnhance
import numpy as np

def preprocess_image(image, size=518):
    """
    Preprocess image for inference.
    
    Args:
        image: PIL Image
        size: Target size (square)
    
    Returns:
        processed_image: Preprocessed PIL Image
    """
    # Ensure RGB
    image = image.convert("RGB")
    
    # Auto-rotate based on EXIF
    image = ImageOps.exif_transpose(image)
    
    # Resize
    image = image.resize((size, size), Image.BICUBIC)
    
    # Light enhancement
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.05)
    
    return image

def is_valid_image(image):
    """
    Check if image is valid.
    
    Args:
        image: PIL Image
    
    Returns:
        is_valid: Boolean
    """
    try:
        image.verify()
        return True
    except Exception:
        return False


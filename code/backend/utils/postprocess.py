"""
BACKEND UTILS: POSTPROCESSING
-----------------------------
Postprocessing utilities for API responses.
"""

import numpy as np

def normalize_score(score, method="sigmoid"):
    """
    Normalize anomaly score to [0, 1] range.
    
    Args:
        score: Raw anomaly score
        method: Normalization method ("sigmoid" or "minmax")
    
    Returns:
        normalized_score: Score in [0, 1]
    """
    if method == "sigmoid":
        return 1 / (1 + np.exp(-score))
    elif method == "minmax":
        # Assuming score is already in reasonable range
        return np.clip((score + 5) / 10, 0, 1)
    else:
        return score

def format_prediction(image_score, patch_scores, threshold=0.5):
    """
    Format prediction results for API response.
    
    Args:
        image_score: Image-level anomaly score
        patch_scores: Patch-level scores
        threshold: Classification threshold
    
    Returns:
        result: Dictionary with prediction results
    """
    normalized_score = normalize_score(image_score)
    is_anomaly = normalized_score > threshold
    
    # Get top anomalous patches
    top_patches = np.argsort(patch_scores)[-5:][::-1]
    top_scores = patch_scores[top_patches]
    
    return {
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": float(normalized_score),
        "raw_score": float(image_score),
        "top_anomalous_patches": {
            "indices": top_patches.tolist(),
            "scores": top_scores.tolist()
        }
    }


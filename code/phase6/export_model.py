"""
PHASE 6: MODEL EXPORT
---------------------
Export PyTorch model to ONNX format for deployment.

Usage:
    python export_model.py \
        --checkpoint checkpoints/best_model.pth \
        --model_config configs/model_config.json \
        --output_path model.onnx
"""

import argparse
import json
import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from phase3.discriminator import create_discriminator

def export_to_onnx(checkpoint_path, model_config_path, output_path, device=None):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        checkpoint_path: Path to PyTorch checkpoint
        model_config_path: Path to model config JSON
        output_path: Path to save ONNX model
        device: Device to use
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    # Load config
    with open(model_config_path, "r") as f:
        model_config = json.load(f)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model
    embed_dim = model_config["dinov2"]["embed_dim"]
    model = create_discriminator(
        model_type="cross_patch",
        embed_dim=embed_dim,
        num_heads=8,
        num_layers=2,
        dropout=0.1
    ).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Create dummy input
    # Typical: [batch, num_patches, embed_dim]
    # For 518x518 image with patch_size=14: 37*37 = 1369 patches
    num_patches = (518 // 14) ** 2
    dummy_input = torch.randn(1, num_patches, embed_dim).to(device)
    
    # Export to ONNX
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Exporting model to ONNX: {output_path}")
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=["patch_features"],
        output_names=["patch_scores", "image_score"],
        dynamic_axes={
            "patch_features": {0: "batch_size", 1: "num_patches"},
            "patch_scores": {0: "batch_size", 1: "num_patches"},
            "image_score": {0: "batch_size"}
        },
        opset_version=11,
        do_constant_folding=True
    )
    
    print(f"✓ Model exported successfully to {output_path}")
    print(f"  Input shape: [batch, num_patches, {embed_dim}]")
    print(f"  Output shapes: [batch, num_patches], [batch]")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to PyTorch checkpoint")
    parser.add_argument("--model_config", type=str, required=True,
                        help="Path to model_config.json")
    parser.add_argument("--output_path", type=str, default="model.onnx",
                        help="Path to save ONNX model")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu). Auto-detect if not specified")
    
    args = parser.parse_args()
    
    export_to_onnx(
        checkpoint_path=args.checkpoint,
        model_config_path=args.model_config,
        output_path=args.output_path,
        device=args.device
    )
    
    print("\n✨ Export complete!")

if __name__ == "__main__":
    main()


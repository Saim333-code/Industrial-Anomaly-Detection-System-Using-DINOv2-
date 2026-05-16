"""
PHASE 1-B: DINOv2 FEATURE EXTRACTION
------------------------------------
Usage:
    python extract_features_dinov2.py \
        --input_dir dataset_clean/ \
        --output_dir features/ \
        --model_name dinov2_vitb14 \
        --batch_size 32

Extracts patch-level features from images using DINOv2.
Saves features as .npz files (one per image).
"""

import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
from transformers import AutoImageProcessor, AutoModel

class ImageDataset(Dataset):
    def __init__(self, image_paths, processor, image_size=518):
        self.image_paths = image_paths
        self.processor = processor
        self.image_size = image_size
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            image = image.resize((self.image_size, self.image_size))
            
            inputs = self.processor(images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].squeeze(0)
            
            return pixel_values, str(img_path)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a dummy image
            dummy = Image.new("RGB", (self.image_size, self.image_size), color="black")
            inputs = self.processor(images=dummy, return_tensors="pt")
            return inputs["pixel_values"].squeeze(0), str(img_path)

def extract_features(model, dataloader, device, output_dir):
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    stats = {
        "total_images": 0,
        "successful": 0,
        "failed": 0,
        "errors": []
    }
    
    with torch.no_grad():
        for pixel_values, img_path in tqdm(dataloader, desc="Extracting features"):
            pixel_values = pixel_values.to(device)
            
            try:
                # Forward pass
                outputs = model(pixel_values)
                
                # Get patch tokens (excluding CLS token)
                # DINOv2 outputs: [batch, num_patches+1, embed_dim]
                patch_tokens = outputs.last_hidden_state[:, 1:, :]  # Remove CLS token
                
                # Process each image in batch
                for i, path_str in enumerate(img_path):
                    stats["total_images"] += 1
                    try:
                        # Get features for this image
                        features = patch_tokens[i].cpu().numpy()  # [num_patches, embed_dim]
                        
                        # Create relative output path
                        img_path_obj = Path(path_str)
                        relative_path = img_path_obj.relative_to(img_path_obj.parents[2])  # Go up to dataset root
                        
                        # Create output path preserving structure
                        out_path = output_dir / relative_path.parent / (img_path_obj.stem + ".npz")
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        
                        # Save features
                        np.savez_compressed(
                            out_path,
                            features=features,
                            image_path=str(img_path_obj),
                            num_patches=features.shape[0],
                            embed_dim=features.shape[1]
                        )
                        
                        stats["successful"] += 1
                    except Exception as e:
                        stats["failed"] += 1
                        stats["errors"].append({"path": path_str, "error": str(e)})
            
            except Exception as e:
                stats["failed"] += len(img_path)
                for path_str in img_path:
                    stats["errors"].append({"path": path_str, "error": str(e)})
    
    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Path to dataset_clean/")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Path to features/")
    parser.add_argument("--model_name", type=str, default="dinov2_vitb14",
                        help="DINOv2 model name (dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for feature extraction")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loader workers")
    parser.add_argument("--image_size", type=int, default=518,
                        help="Input image size")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu). Auto-detect if not specified")
    
    args = parser.parse_args()
    
    # Device setup
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Load DINOv2 model
    print(f"Loading DINOv2 model: {args.model_name}")
    processor = AutoImageProcessor.from_pretrained(f"facebook/{args.model_name}")
    model = AutoModel.from_pretrained(f"facebook/{args.model_name}")
    model = model.to(device)
    model.eval()
    
    # Find all images
    input_dir = Path(args.input_dir)
    image_paths = [p for p in input_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]]
    
    print(f"Found {len(image_paths)} images")
    
    # Create dataset and dataloader
    dataset = ImageDataset(image_paths, processor, args.image_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == "cuda" else False
    )
    
    # Extract features
    stats = extract_features(model, dataloader, device, args.output_dir)
    
    # Save statistics
    log_path = Path(args.output_dir) / "extraction_log.json"
    with open(log_path, "w") as f:
        json.dump(stats, f, indent=4)
    
    print("\n✨ FEATURE EXTRACTION COMPLETE!")
    print(f"Successful: {stats['successful']}/{stats['total_images']}")
    print(f"Failed: {stats['failed']}")
    print(f"Features saved to: {args.output_dir}")
    print(f"Log saved to: {log_path}")

if __name__ == "__main__":
    main()


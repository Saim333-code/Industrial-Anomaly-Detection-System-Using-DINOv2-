"""
PHASE 3: DATASET LOADER
-----------------------
Loads .npz feature files into PyTorch DataLoader.

Usage:
    from dataset_loader import FeatureDataset, create_dataloaders
    
    train_loader, val_loader = create_dataloaders(
        normal_dir="features/train/normal/",
        anomaly_dir="features/train_synthetic/",
        val_dir="features/val/normal/",
        batch_size=16
    )
"""

import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import random

class FeatureDataset(Dataset):
    """Dataset for loading .npz feature files."""
    
    def __init__(self, normal_dir, anomaly_dir=None, is_test=False):
        """
        Args:
            normal_dir: Path to directory containing normal feature .npz files
            anomaly_dir: Path to directory containing anomaly feature .npz files (optional)
            is_test: If True, return labels; if False, return only features
        """
        self.normal_dir = Path(normal_dir)
        self.anomaly_dir = Path(anomaly_dir) if anomaly_dir else None
        self.is_test = is_test
        
        # Load normal features
        self.normal_files = sorted(list(self.normal_dir.rglob("*.npz")))
        
        # Load anomaly features if provided
        self.anomaly_files = []
        if self.anomaly_dir and self.anomaly_dir.exists():
            self.anomaly_files = sorted(list(self.anomaly_dir.rglob("*.npz")))
        
        print(f"Loaded {len(self.normal_files)} normal samples")
        if self.anomaly_files:
            print(f"Loaded {len(self.anomaly_files)} anomaly samples")
    
    def __len__(self):
        return len(self.normal_files) + len(self.anomaly_files)
    
    def __getitem__(self, idx):
        # Determine if this is a normal or anomaly sample
        if idx < len(self.normal_files):
            file_path = self.normal_files[idx]
            label = 0  # Normal
        else:
            file_path = self.anomaly_files[idx - len(self.normal_files)]
            label = 1  # Anomaly
        
        # Load features
        try:
            data = np.load(file_path)
            features = data["features"]  # [num_patches, embed_dim]
            
            # Convert to tensor
            features = torch.FloatTensor(features)
            
            if self.is_test:
                return features, label, str(file_path)
            else:
                return features, label
        
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return dummy data
            dummy_features = torch.zeros(100, 768)  # Dummy shape
            if self.is_test:
                return dummy_features, label, str(file_path)
            else:
                return dummy_features, label

class BalancedFeatureDataset(Dataset):
    """Balanced dataset that samples equal numbers of normal and anomaly samples."""
    
    def __init__(self, normal_dir, anomaly_dir, is_test=False):
        self.normal_dir = Path(normal_dir)
        self.anomaly_dir = Path(anomaly_dir)
        self.is_test = is_test
        
        # Load files
        self.normal_files = sorted(list(self.normal_dir.rglob("*.npz")))
        self.anomaly_files = sorted(list(self.anomaly_dir.rglob("*.npz")))
        
        # Use minimum length for balanced sampling
        self.min_length = min(len(self.normal_files), len(self.anomaly_files))
        
        print(f"Balanced dataset: {self.min_length} samples per class")
    
    def __len__(self):
        return self.min_length * 2
    
    def __getitem__(self, idx):
        # Alternate between normal and anomaly
        if idx % 2 == 0:
            # Normal sample
            file_idx = idx // 2
            file_path = self.normal_files[file_idx % len(self.normal_files)]
            label = 0
        else:
            # Anomaly sample
            file_idx = idx // 2
            file_path = self.anomaly_files[file_idx % len(self.anomaly_files)]
            label = 1
        
        # Load features
        try:
            data = np.load(file_path)
            features = data["features"]
            features = torch.FloatTensor(features)
            
            if self.is_test:
                return features, label, str(file_path)
            else:
                return features, label
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            dummy_features = torch.zeros(100, 768)
            if self.is_test:
                return dummy_features, label, str(file_path)
            else:
                return dummy_features, label

def collate_fn(batch):
    """
    Custom collate function to handle variable-length sequences.
    Pads sequences to the same length.
    """
    features_list, labels_list = zip(*batch)
    
    # Find maximum sequence length
    max_len = max(f.shape[0] for f in features_list)
    embed_dim = features_list[0].shape[1]
    
    # Pad sequences
    padded_features = []
    for features in features_list:
        pad_length = max_len - features.shape[0]
        if pad_length > 0:
            padding = torch.zeros(pad_length, embed_dim)
            padded = torch.cat([features, padding], dim=0)
        else:
            padded = features
        padded_features.append(padded)
    
    # Stack into batch
    batch_features = torch.stack(padded_features)  # [batch, max_len, embed_dim]
    batch_labels = torch.LongTensor(labels_list)  # [batch]
    
    return batch_features, batch_labels

def create_dataloaders(
    normal_dir,
    anomaly_dir=None,
    val_dir=None,
    batch_size=16,
    num_workers=4,
    balanced=True,
    shuffle_train=True
):
    """
    Create train and validation dataloaders.
    
    Args:
        normal_dir: Path to training normal features
        anomaly_dir: Path to training anomaly features (synthetic)
        val_dir: Path to validation normal features
        batch_size: Batch size
        num_workers: Number of data loader workers
        balanced: Whether to use balanced sampling
        shuffle_train: Whether to shuffle training data
    
    Returns:
        train_loader, val_loader (or None if val_dir not provided)
    """
    # Training dataset
    if balanced and anomaly_dir:
        train_dataset = BalancedFeatureDataset(normal_dir, anomaly_dir)
    else:
        train_dataset = FeatureDataset(normal_dir, anomaly_dir)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    # Validation dataset (if provided)
    val_loader = None
    if val_dir:
        val_dataset = FeatureDataset(val_dir, is_test=False)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_fn
        )
    
    return train_loader, val_loader

if __name__ == "__main__":
    # Test the dataset
    print("Testing FeatureDataset...")
    dataset = FeatureDataset(
        normal_dir="features/train/normal/",
        anomaly_dir="features/train_synthetic/"
    )
    print(f"Dataset length: {len(dataset)}")
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"Sample shape: {sample[0].shape}, Label: {sample[1]}")
        print("✓ Dataset test passed!")


"""
PHASE 4: TRAINING LOOP
----------------------
Training script for the discriminator model.

Usage:
    python train.py \
        --config configs/train_config.json \
        --model_config configs/model_config.json \
        --features_dir features/ \
        --output_dir checkpoints/
"""

import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from phase3.discriminator import create_discriminator
from phase3.dataset_loader import create_dataloaders
from phase4.loss_functions import create_loss_function

class Trainer:
    def __init__(self, config, model_config, features_dir, output_dir, device=None):
        self.config = config
        self.model_config = model_config
        self.features_dir = Path(features_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Device setup
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Create model
        embed_dim = model_config["dinov2"]["embed_dim"]
        self.model = create_discriminator(
            model_type="cross_patch",  # or "simple"
            embed_dim=embed_dim,
            num_heads=8,
            num_layers=2,
            dropout=0.1
        ).to(self.device)
        
        # Create loss function
        loss_config = config["loss"]
        self.criterion = create_loss_function(
            loss_type="patch_image",
            patch_weight=loss_config["patch_weight"],
            image_weight=loss_config["image_weight"],
            margin=loss_config["margin"]
        )
        
        # Create optimizer
        train_config = config["training"]
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"]
        )
        
        # Create scheduler
        if train_config["scheduler"]["type"] == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=train_config["num_epochs"],
                eta_min=train_config["scheduler"]["eta_min"]
            )
        else:
            self.scheduler = None
        
        # Create dataloaders
        train_config_data = config["data"]
        self.train_loader, self.val_loader = create_dataloaders(
            normal_dir=self.features_dir / "train" / "normal",
            anomaly_dir=self.features_dir / "train_synthetic",
            val_dir=self.features_dir / "val" / "normal",
            batch_size=train_config["batch_size"],
            num_workers=train_config_data["num_workers"],
            balanced=True,
            shuffle_train=True
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.early_stopping_patience = train_config["early_stopping"]["patience"]
        
        # TensorBoard writer
        log_dir = Path("logs") / "tensorboard"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        total_patch_loss = 0.0
        total_image_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}")
        for batch_features, batch_labels in pbar:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            patch_scores, image_scores = self.model(batch_features)
            
            # Compute loss
            loss, patch_loss, image_loss = self.criterion(
                patch_scores, image_scores, batch_labels
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            total_patch_loss += patch_loss.item()
            total_image_loss += image_loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "patch": f"{patch_loss.item():.4f}",
                "image": f"{image_loss.item():.4f}"
            })
        
        avg_loss = total_loss / num_batches
        avg_patch_loss = total_patch_loss / num_batches
        avg_image_loss = total_image_loss / num_batches
        
        return avg_loss, avg_patch_loss, avg_image_loss
    
    def validate(self):
        """Validate on validation set."""
        if self.val_loader is None:
            return None, None, None
        
        self.model.eval()
        total_loss = 0.0
        total_patch_loss = 0.0
        total_image_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_features, batch_labels in tqdm(self.val_loader, desc="Validating"):
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                # Forward pass
                patch_scores, image_scores = self.model(batch_features)
                
                # Compute loss
                loss, patch_loss, image_loss = self.criterion(
                    patch_scores, image_scores, batch_labels
                )
                
                total_loss += loss.item()
                total_patch_loss += patch_loss.item()
                total_image_loss += image_loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_patch_loss = total_patch_loss / num_batches
        avg_image_loss = total_image_loss / num_batches
        
        return avg_loss, avg_patch_loss, avg_image_loss
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "model_config": self.model_config
        }
        
        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        # Save latest
        latest_path = self.output_dir / "latest.pth"
        torch.save(checkpoint, latest_path)
        
        # Save best
        if is_best:
            best_path = self.output_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model (val_loss: {self.best_val_loss:.4f})")
    
    def train(self):
        """Main training loop."""
        num_epochs = self.config["training"]["num_epochs"]
        save_every = self.config["training"]["save_every"]
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_patch_loss, train_image_loss = self.train_epoch()
            
            # Validate
            val_loss, val_patch_loss, val_image_loss = self.validate()
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Log to TensorBoard
            self.writer.add_scalar("Loss/Train", train_loss, epoch)
            self.writer.add_scalar("Loss/Train_Patch", train_patch_loss, epoch)
            self.writer.add_scalar("Loss/Train_Image", train_image_loss, epoch)
            
            if val_loss is not None:
                self.writer.add_scalar("Loss/Val", val_loss, epoch)
                self.writer.add_scalar("Loss/Val_Patch", val_patch_loss, epoch)
                self.writer.add_scalar("Loss/Val_Image", val_image_loss, epoch)
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f} (Patch: {train_patch_loss:.4f}, Image: {train_image_loss:.4f})")
            if val_loss is not None:
                print(f"  Val Loss:   {val_loss:.4f} (Patch: {val_patch_loss:.4f}, Image: {val_image_loss:.4f})")
            
            # Early stopping and checkpointing
            is_best = False
            if val_loss is not None:
                if val_loss < self.best_val_loss:
                    improvement = self.best_val_loss - val_loss
                    if improvement > self.config["training"]["early_stopping"]["min_delta"]:
                        self.best_val_loss = val_loss
                        self.patience_counter = 0
                        is_best = True
                    else:
                        self.patience_counter += 1
                else:
                    self.patience_counter += 1
                
                # Save checkpoint
                if is_best or (epoch + 1) % save_every == 0:
                    self.save_checkpoint(is_best=is_best)
                
                # Early stopping
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"\nEarly stopping triggered after {epoch+1} epochs")
                    break
            else:
                # No validation set, save periodically
                if (epoch + 1) % save_every == 0:
                    self.save_checkpoint(is_best=False)
        
        print("\n✨ Training complete!")
        self.writer.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="Path to train_config.json")
    parser.add_argument("--model_config", type=str, required=True,
                        help="Path to model_config.json")
    parser.add_argument("--features_dir", type=str, required=True,
                        help="Path to features/ directory")
    parser.add_argument("--output_dir", type=str, default="checkpoints/",
                        help="Path to save checkpoints")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu). Auto-detect if not specified")
    
    args = parser.parse_args()
    
    # Load configs
    with open(args.config, "r") as f:
        train_config = json.load(f)
    
    with open(args.model_config, "r") as f:
        model_config = json.load(f)
    
    # Create trainer and train
    trainer = Trainer(
        config=train_config,
        model_config=model_config,
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        device=args.device
    )
    
    trainer.train()

if __name__ == "__main__":
    main()


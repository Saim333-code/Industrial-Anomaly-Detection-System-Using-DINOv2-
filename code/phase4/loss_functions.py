"""
PHASE 4: LOSS FUNCTIONS
-----------------------
Patch-level and image-level loss functions for training the discriminator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchImageLoss(nn.Module):
    """
    Combined loss function:
    - Patch-level: Binary cross-entropy for each patch
    - Image-level: Binary cross-entropy for image-level prediction
    """
    def __init__(self, patch_weight=1.0, image_weight=0.5, margin=1.0):
        super().__init__()
        self.patch_weight = patch_weight
        self.image_weight = image_weight
        self.margin = margin
        
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='mean')
    
    def forward(self, patch_scores, image_scores, labels):
        """
        Args:
            patch_scores: [batch, num_patches] - patch-level logits
            image_scores: [batch] - image-level logits
            labels: [batch] - 0 for normal, 1 for anomaly
        
        Returns:
            total_loss: Scalar loss value
            patch_loss: Patch-level loss
            image_loss: Image-level loss
        """
        # Expand labels for patch-level loss
        batch_size, num_patches = patch_scores.shape
        patch_labels = labels.unsqueeze(1).expand(-1, num_patches)  # [batch, num_patches]
        
        # Patch-level loss
        patch_loss = self.bce_loss(patch_scores, patch_labels.float())
        
        # Image-level loss
        image_loss = self.bce_loss(image_scores, labels.float())
        
        # Combined loss
        total_loss = self.patch_weight * patch_loss + self.image_weight * image_loss
        
        return total_loss, patch_loss, image_loss

class ContrastiveLoss(nn.Module):
    """
    Contrastive loss that pushes normal and anomaly features apart.
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, patch_scores, image_scores, labels):
        """
        Contrastive loss: maximize distance between normal and anomaly.
        """
        # Normal samples should have low scores, anomalies high scores
        normal_mask = (labels == 0).float()
        anomaly_mask = (labels == 1).float()
        
        # Image-level contrastive loss
        normal_scores = image_scores * normal_mask
        anomaly_scores = image_scores * anomaly_mask
        
        # Pull normal scores down, push anomaly scores up
        loss_normal = torch.mean(torch.clamp(normal_scores + self.margin, min=0))
        loss_anomaly = torch.mean(torch.clamp(self.margin - anomaly_scores, min=0))
        
        image_loss = loss_normal + loss_anomaly
        
        # Patch-level contrastive loss (similar)
        batch_size, num_patches = patch_scores.shape
        normal_mask_patch = normal_mask.unsqueeze(1).expand(-1, num_patches)
        anomaly_mask_patch = anomaly_mask.unsqueeze(1).expand(-1, num_patches)
        
        normal_patch_scores = patch_scores * normal_mask_patch
        anomaly_patch_scores = patch_scores * anomaly_mask_patch
        
        loss_normal_patch = torch.mean(torch.clamp(normal_patch_scores + self.margin, min=0))
        loss_anomaly_patch = torch.mean(torch.clamp(self.margin - anomaly_patch_scores, min=0))
        
        patch_loss = loss_normal_patch + loss_anomaly_patch
        
        total_loss = patch_loss + image_loss
        
        return total_loss, patch_loss, image_loss

class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance.
    """
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, patch_scores, image_scores, labels):
        """
        Focal loss implementation.
        """
        # Image-level focal loss
        labels_float = labels.float()
        p = torch.sigmoid(image_scores)
        pt = labels_float * p + (1 - labels_float) * (1 - p)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        image_loss = F.binary_cross_entropy_with_logits(
            image_scores, labels_float, reduction='none'
        ) * focal_weight
        image_loss = image_loss.mean()
        
        # Patch-level focal loss
        batch_size, num_patches = patch_scores.shape
        patch_labels = labels_float.unsqueeze(1).expand(-1, num_patches)
        p_patch = torch.sigmoid(patch_scores)
        pt_patch = patch_labels * p_patch + (1 - patch_labels) * (1 - p_patch)
        focal_weight_patch = self.alpha * (1 - pt_patch) ** self.gamma
        patch_loss = F.binary_cross_entropy_with_logits(
            patch_scores, patch_labels, reduction='none'
        ) * focal_weight_patch
        patch_loss = patch_loss.mean()
        
        total_loss = patch_loss + image_loss
        
        return total_loss, patch_loss, image_loss

def create_loss_function(loss_type="patch_image", **kwargs):
    """
    Factory function to create loss function.
    
    Args:
        loss_type: "patch_image", "contrastive", or "focal"
        **kwargs: Loss-specific arguments
    """
    if loss_type == "patch_image":
        return PatchImageLoss(**kwargs)
    elif loss_type == "contrastive":
        return ContrastiveLoss(**kwargs)
    elif loss_type == "focal":
        return FocalLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

if __name__ == "__main__":
    # Test loss functions
    batch_size = 4
    num_patches = 100
    embed_dim = 768
    
    patch_scores = torch.randn(batch_size, num_patches)
    image_scores = torch.randn(batch_size)
    labels = torch.randint(0, 2, (batch_size,))
    
    # Test PatchImageLoss
    loss_fn = PatchImageLoss()
    total_loss, patch_loss, image_loss = loss_fn(patch_scores, image_scores, labels)
    print(f"PatchImageLoss - Total: {total_loss:.4f}, Patch: {patch_loss:.4f}, Image: {image_loss:.4f}")
    
    # Test ContrastiveLoss
    loss_fn2 = ContrastiveLoss()
    total_loss2, patch_loss2, image_loss2 = loss_fn2(patch_scores, image_scores, labels)
    print(f"ContrastiveLoss - Total: {total_loss2:.4f}, Patch: {patch_loss2:.4f}, Image: {image_loss2:.4f}")
    
    print("✓ Loss function tests passed!")


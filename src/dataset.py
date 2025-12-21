"""
Dataset module for car vs bike image classification.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path


class CarBikeDataset(Dataset):
    """
    Custom Dataset class for loading car vs bike images.
    
    Expects folder structure:
        data/class_a/{train|val}/  (Bikes)
        data/class_b/{train|val}/  (Cars)
    """
    
    def __init__(self, data_root, split='train', transform=None):
        """
        Args:
            data_root: Path to 'data' folder
            split: 'train' or 'val'
            transform: Optional transform pipeline (if None, uses defaults)
        """
        self.data_root = Path(data_root)
        self.split = split
        self.classes = ['class_a', 'class_b']  # Bikes, Cars
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Collect all image paths with labels
        self.samples = []
        for class_name in self.classes:
            class_dir = self.data_root / class_name / split
            if not class_dir.exists():
                continue
                
            # Get all image files
            image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
            for img_path in class_dir.iterdir():
                if img_path.is_file() and img_path.suffix in image_extensions:
                    label = self.class_to_idx[class_name]
                    self.samples.append((str(img_path), label))
        
        # Set transforms
        if transform is None:
            self.transform = self._get_default_transforms()
        else:
            self.transform = transform
    
    def _get_default_transforms(self):
        """Returns appropriate transforms based on split."""
        if self.split == 'train':
            # Training: augmentation + normalization
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet stats
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            # Validation: only resize + normalization (no augmentation)
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a blank image if loading fails
            image = Image.new('RGB', (224, 224))
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_loaders(data_root, batch_size=32, num_workers=0):
    """
    Creates train and validation DataLoaders.
    
    Args:
        data_root: Path to 'data' folder
        batch_size: Batch size for training
        num_workers: Number of workers for data loading (0 for Windows)
    
    Returns:
        train_loader, val_loader
    """
    train_dataset = CarBikeDataset(data_root, split='train')
    val_dataset = CarBikeDataset(data_root, split='val')
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )
    
    return train_loader, val_loader


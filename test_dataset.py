"""
Quick sanity check for the dataset and data loaders.
Run this to verify images are loading correctly.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
from pathlib import Path
from src.dataset import get_data_loaders

if __name__ == "__main__":
    # Path to data folder
    data_root = Path(__file__).parent / "data"
    
    print("Loading datasets...")
    train_loader, val_loader = get_data_loaders(
        data_root, 
        batch_size=16,  # Small batch for testing
        num_workers=0   # Windows-friendly
    )
    
    print(f"\n✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    
    # Get one batch
    print("\nFetching a training batch...")
    images, labels = next(iter(train_loader))
    
    print(f"✓ Batch shape: {images.shape}")  # Should be [batch, channels, H, W]
    print(f"✓ Labels shape: {labels.shape}")  # Should be [batch]
    print(f"✓ Label values: {labels.unique().tolist()}")  # Should be [0, 1]
    
    # Check class distribution in batch
    from collections import Counter
    label_counts = Counter(labels.tolist())
    print(f"✓ Class distribution in batch: {dict(label_counts)}")
    
    print("\n✅ Dataset test passed!")


"""
Script to organize and split dataset into train/val folders.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""

import os
import shutil
import random
from pathlib import Path

# Paths
DESKTOP = Path(r"C:\Users\jpak2\OneDrive\Рабочий стол")
DATASET_PATH = DESKTOP / "car-bike-dataset"
PROJECT_ROOT = Path(__file__).parent  # Gets the folder where this script is located
DATA_PATH = PROJECT_ROOT / "data"

# Mapping: Bike -> class_a, Car -> class_b
CLASS_MAPPING = {
    "Bike": "class_a",
    "Car": "class_b"
}

def organize_class(source_class, dest_class, train_ratio=0.8):
    """
    Split images from source_class folder into train/val and copy to dest_class folders.
    
    Args:
        source_class: Name of source folder (e.g., "Bike")
        dest_class: Name of destination folder (e.g., "class_a")
        train_ratio: Proportion for training (default 0.8 = 80%)
    """
    source_dir = DATASET_PATH / source_class
    if not source_dir.exists():
        print(f"❌ Source folder not found: {source_dir}")
        return
    
    # Get all image files (jpg, jpeg, png)
    image_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    image_files = [f for f in source_dir.iterdir() 
                   if f.is_file() and f.suffix in image_extensions]
    
    if not image_files:
        print(f"❌ No images found in {source_dir}")
        return
    
    # Shuffle and split
    random.seed(42)  # For reproducibility
    random.shuffle(image_files)
    
    split_idx = int(len(image_files) * train_ratio)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]
    
    # Copy files
    train_dest = DATA_PATH / dest_class / "train"
    val_dest = DATA_PATH / dest_class / "val"
    train_dest.mkdir(parents=True, exist_ok=True)
    val_dest.mkdir(parents=True, exist_ok=True)
    
    for f in train_files:
        shutil.copy2(f, train_dest / f.name)
    for f in val_files:
        shutil.copy2(f, val_dest / f.name)
    
    print(f"✅ {source_class} -> {dest_class}: {len(train_files)} train, {len(val_files)} val")

if __name__ == "__main__":
    print("Organizing dataset...")
    for source, dest in CLASS_MAPPING.items():
        organize_class(source, dest)
    print("\n✅ Dataset organization complete!")
"""
Training script for car vs bike classifier using transfer learning.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from pathlib import Path
import time
from collections import defaultdict

from src.dataset import get_data_loaders
from src.model import get_model


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train model for one epoch. Returns average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate model on validation set. Returns average loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def train_model(
    data_root='data',
    model_name='resnet50',
    batch_size=32,
    num_epochs=10,
    learning_rate=0.001,
    freeze_backbone=False,
    save_path='models/best_model.pth'
):
    """
    Main training function.
    
    Args:
        data_root: Path to data folder
        model_name: 'resnet50' or 'mobilenet_v3_small'
        batch_size: Batch size
        num_epochs: Number of training epochs
        learning_rate: Initial learning rate
        freeze_backbone: If True, only train classifier head
        save_path: Where to save best model
    """
    # Setup device (CPU in my case, since AMD GPU not supported by PyTorch)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print("Loading data...")
    train_loader, val_loader = get_data_loaders(
        data_root, 
        batch_size=batch_size,
        num_workers=0  # Windows-friendly
    )
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model with transfer learning
    print(f"Creating {model_name} model...")
    model = get_model(
        model_name=model_name,
        num_classes=2,  # Binary classification: cars vs bikes
        pretrained=True,  # Use ImageNet pretrained weights
        freeze_backbone=freeze_backbone  # Freeze backbone layers, train only head
    )
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()  # Standard for multi-class classification
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = StepLR(optimizer, step_size=7, gamma=0.1)  # Reduce LR every 7 epochs
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    print("\nStarting training...")
    print("-" * 60)
    
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'model_name': model_name,
            }, save_path)
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        elapsed = time.time() - start_time
        
        print(f"Epoch [{epoch}/{num_epochs}] ({elapsed:.1f}s)")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
        print()
    
    print("-" * 60)
    print(f"Training complete! Best Val Acc: {best_val_acc:.2f}%")
    print(f"Best model saved to: {save_path}")
    
    # Save history for plotting
    history_path = Path(save_path).parent / 'training_history.pkl'
    import pickle
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"Training history saved to: {history_path}")
    
    return model, history


if __name__ == "__main__":
    # Configuration
    config = {
        'data_root': 'data',
        'model_name': 'resnet50',  # or 'mobilenet_v3_small'
        'batch_size': 32,
        'num_epochs': 5,  # Reduced to 5 epochs for faster training (you can increase later)
        'learning_rate': 0.001,
        'freeze_backbone': True,  # Start with frozen backbone
        'save_path': 'models/best_model.pth'
    }
    
    # Train
    model, history = train_model(**config)


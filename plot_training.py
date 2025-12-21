"""
Plot training curves from training history.
Run this after training to generate loss/accuracy curves for the report.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
import matplotlib.pyplot as plt
import pickle
from pathlib import Path


def plot_training_curves(history, save_path='results/training_curves.png'):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        history: Dict with 'train_loss', 'train_acc', 'val_loss', 'val_acc' lists
        save_path: Where to save the plot
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curve
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy curve
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"✓ Training curves saved to {save_path}")


if __name__ == "__main__":
    import pickle
    from pathlib import Path
    
    history_path = Path('models/training_history.pkl')
    
    if not history_path.exists():
        print(f"Error: Training history not found at {history_path}")
        print("Run train.py first to generate training history.")
    else:
        with open(history_path, 'rb') as f:
            history = pickle.load(f)
        
        print(f"Loaded training history from {history_path}")
        plot_training_curves(history)


"""
Evaluation script: compute metrics, confusion matrix, ROC curve.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
from pathlib import Path

from src.dataset import get_data_loaders
from src.model import get_model


def evaluate_model(model_path, data_root='data', batch_size=32):
    """
    Evaluate model on validation set and compute all metrics.
    
    Returns:
        Dictionary with metrics and predictions
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    model_name = checkpoint.get('model_name', 'resnet50')
    
    model = get_model(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Data loader
    _, val_loader = get_data_loaders(data_root, batch_size=batch_size, num_workers=0)
    
    # Collect predictions
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy()[:, 1])  # Probability of class 1 (Car)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    roc_auc = roc_auc_score(all_labels, all_probs)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # ROC curve
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'roc_curve': (fpr, tpr),
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs
    }
    
    return results


def plot_results(results, save_dir='results'):
    """Save plots for report."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Confusion matrix
    plt.figure(figsize=(8, 6))
    cm = results['confusion_matrix']
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Bike (0)', 'Car (1)'])
    plt.yticks(tick_marks, ['Bike (0)', 'Car (1)'])
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(2):
        for j in range(2):
            plt.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_dir / 'confusion_matrix.png', dpi=150)
    plt.close()
    
    # ROC curve
    plt.figure(figsize=(8, 6))
    fpr, tpr = results['roc_curve']
    plt.plot(fpr, tpr, label=f"ROC (AUC = {results['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_dir / 'roc_curve.png', dpi=150)
    plt.close()
    
    print(f"✓ Plots saved to {save_dir}/")


def print_metrics(results):
    """Print all metrics in a formatted way."""
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)
    print(f"Accuracy:  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1 Score:  {results['f1']:.4f}")
    print(f"ROC-AUC:   {results['roc_auc']:.4f}")
    print("\nConfusion Matrix:")
    cm = results['confusion_matrix']
    print(f"           Predicted")
    print(f"         Bike    Car")
    print(f"Bike    {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"Car     {cm[1,0]:5d}  {cm[1,1]:5d}")
    print("=" * 60)


if __name__ == "__main__":
    model_path = 'models/best_model.pth'
    data_root = 'data'
    
    print("Evaluating model...")
    results = evaluate_model(model_path, data_root)
    
    print_metrics(results)
    plot_results(results)
    
    print("\n✅ Evaluation complete!")


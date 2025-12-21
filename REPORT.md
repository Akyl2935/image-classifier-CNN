# Image Classification Report: Cars vs Bikes

**Student:** Akyl Abdrakhmanov  
**Student ID:** 41984  
**Course:** Deep Learning Lab 01  
**Project:** Binary Image Classification Assignment  
**Date:** 2024

## Task & Dataset Description

**Task:** Binary image classification to distinguish between cars and bikes.

**Dataset:** Car-Bike Dataset from Kaggle
- **Class A (Bikes):** ~2000 images
- **Class B (Cars):** ~2000 images
- **Total:** ~4000 images

**Data Organization:**
```
data/
  class_a/  (Bikes)
    train/  - 1600 images
    val/    - 400 images
  class_b/  (Cars)
    train/  - 1600 images
    val/    - 400 images
```

**Train/Validation Split:** 80% / 20% (random split with seed=42)

---

## Data Preprocessing & Transforms

**Training Transforms:**
- Resize to 256×256
- Random crop to 224×224
- Random horizontal flip (p=0.5)
- Normalize using ImageNet statistics:
  - Mean: [0.485, 0.456, 0.406]
  - Std: [0.229, 0.224, 0.225]
- Convert to tensor

**Validation Transforms:**
- Resize to 224×224
- Normalize (same as training)
- Convert to tensor

**Why ImageNet normalization?** Transfer learning from ImageNet-pretrained models requires matching normalization.

---

## Model Architecture

**Base Model:** ResNet-50 (ImageNet pretrained)

**Modifications:**
- Replaced final fully connected layer: 1000 classes → 2 classes
- **Training Strategy:**
  1. **Phase 1:** Freeze backbone, train only classifier head
  2. **Phase 2 (Optional):** Fine-tune last N layers

**Model Parameters:**
- Total parameters: [X]M
- Trainable parameters (frozen backbone): [Y]K
- Trainable parameters (fine-tuned): [Z]M

---

## Training Configuration

**Hyperparameters:**
- Batch size: 32
- Learning rate: 0.001
- Optimizer: Adam
- Scheduler: StepLR (step_size=7, gamma=0.1)
- Loss function: CrossEntropyLoss
- Number of epochs: 5
- Device: CPU (AMD RX560X - PyTorch doesn't support AMD GPU on Windows)
- Freeze backbone: True (only classifier head trained initially)

**Training History:**
- Best validation accuracy: 99.00% at epoch 5
- Training accuracy (final epoch): 99.06%
- Training completed successfully

---

## Results

### Metrics (Validation Set)

| Metric | Value |
|--------|-------|
| Accuracy | 0.9900 (99.00%) |
| Precision | [Run evaluate.py to get full metrics] |
| Recall | [Run evaluate.py to get full metrics] |
| F1 Score | [Run evaluate.py to get full metrics] |
| ROC-AUC | [Run evaluate.py to get full metrics] |

*Note: Run `python evaluate.py` to compute full evaluation metrics including precision, recall, F1, and ROC-AUC.*

### Confusion Matrix

```
           Predicted
         Bike    Car
Bike    [XX]   [XX]
Car     [XX]   [XX]
```

### Visualizations

See plots in `results/` folder:
- `training_curves.png` - Loss and accuracy over epochs
- `confusion_matrix.png` - Confusion matrix heatmap
- `roc_curve.png` - ROC curve with AUC score

---

## Error Analysis

**Most Common Errors:**
- [Describe patterns observed in misclassifications]

**Sample Misclassified Images:**
- [List or describe 12 most confusing images]

---

## Model Files

**Saved Model:** `models/best_model.pth`
- Contains: model state dict, optimizer state, epoch, validation accuracy

**Usage:**
```bash
python infer.py path/to/image.jpg
```

---

## Limitations & Future Work

**Current Limitations:**
- Trained on CPU (slow training)
- Limited to two classes
- No data augmentation beyond basic flips/crops
- May struggle with unusual angles or lighting

**Future Improvements:**
- Fine-tune entire model (not just head)
- Add more augmentation (rotation, color jitter, etc.)
- Collect more diverse data
- Experiment with different architectures (MobileNetV3 for speed)
- Deploy model with a simple web interface

---

## Reproducibility

**Random Seeds:**
- Data split: 42
- Model initialization: [Note if set]

**To Reproduce:**
1. Install dependencies: `pip install torch torchvision matplotlib scikit-learn pillow`
2. Run `python organize_data.py` to set up dataset
3. Run `python train.py` to train
4. Run `python evaluate.py` to compute metrics
5. Run `python infer.py <image_path>` for inference

---

## References

- PyTorch: https://pytorch.org/
- torchvision models: https://pytorch.org/vision/stable/models.html
- Dataset: [Kaggle car-bike-dataset]


# Car vs Bike Image Classifier

**Student:** Akyl Abdrakhmanov  
**Student ID:** 41984  
**Course:** Deep Learning Lab 01  
**Project:** Binary Image Classification

Binary image classification project using PyTorch and transfer learning (ResNet-50). This project implements a CNN-based classifier to distinguish between cars and bikes in images.

## Project Structure

```
Ai_Image_recognition/
├── data/
│   ├── class_a/      # Bikes
│   │   ├── train/
│   │   └── val/
│   └── class_b/      # Cars
│       ├── train/
│       └── val/
├── src/
│   ├── __init__.py
│   ├── dataset.py    # Dataset and DataLoader
│   └── model.py      # Model architecture
├── models/           # Saved model checkpoints
├── results/          # Evaluation plots and metrics
├── organize_data.py  # Dataset organization script
├── train.py          # Training script
├── evaluate.py       # Evaluation script
├── infer.py          # Inference script
└── test_dataset.py   # Dataset sanity check
```

## Setup

1. **Create virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install torch torchvision matplotlib scikit-learn pillow
   ```

3. **Organize dataset:**
   - Download the car-bike dataset from Kaggle (search for "car-bike-dataset")
   - Extract it to your Desktop as `car-bike-dataset/` folder
   - Run: `python organize_data.py`
   - This splits images 80/20 into train/val folders
   - **Note:** The dataset (~4000 images) is not included in this submission due to size.
     The trained model (`models/best_model.pth`) is included and can be used for inference.

## Usage

### 1. Test Dataset (Optional)
```powershell
python test_dataset.py
```
Verifies images are loading correctly.

### 2. Train Model
```powershell
python train.py
```

**Configuration:** Edit `train.py` to adjust:
- `model_name`: 'resnet50' or 'mobilenet_v3_small'
- `batch_size`: Default 32
- `num_epochs`: Default 10
- `freeze_backbone`: True to train only classifier head

**Output:**
- `models/best_model.pth` - Best model checkpoint
- `models/training_history.pkl` - Training history

### 3. Evaluate Model
```powershell
python evaluate.py
```

**Output:**
- Prints metrics (accuracy, precision, recall, F1, ROC-AUC)
- Saves confusion matrix and ROC curve to `results/`

### 4. Inference on Single Image

**Option A: Interactive Command-Line (Easiest for Demo)**
```powershell
python predict_image.py
```
Then enter image path when prompted. You can drag and drop image path into terminal.

**Option B: GUI Application (Visual Interface)**
```powershell
python predict_gui.py
```
Click "Select Image" button and choose your image file.

**Option C: Command-Line (One-Time)**
```powershell
python infer.py path/to/image.jpg
```

Example:
```powershell
python predict_image.py
# Then paste: data/class_a/val/Bike (1).jpeg
```


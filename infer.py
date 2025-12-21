"""
Inference script: predict class for a single image.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path
import sys

from src.model import get_model


def load_model(model_path, device):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(model_path, map_location=device)
    model_name = checkpoint.get('model_name', 'resnet50')
    
    model = get_model(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model


def preprocess_image(image_path):
    """Apply same transforms as validation set."""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    return image_tensor


def predict(image_path, model_path='models/best_model.pth'):
    """
    Predict class for a single image.
    
    Args:
        image_path: Path to image file
        model_path: Path to trained model checkpoint
    
    Returns:
        class_name, confidence
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = load_model(model_path, device)
    
    # Preprocess image
    image_tensor = preprocess_image(image_path).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    # Map to class names
    class_names = ['Bike', 'Car']
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    return predicted_class, confidence_score


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer.py <image_path> [model_path]")
        print("Example: python infer.py test_image.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else 'models/best_model.pth'
    
    if not Path(image_path).exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    if not Path(model_path).exists():
        print(f"Error: Model not found: {model_path}")
        sys.exit(1)
    
    print(f"Predicting for: {image_path}")
    print(f"Using model: {model_path}\n")
    
    predicted_class, confidence = predict(image_path, model_path)
    
    print("=" * 50)
    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")
    print("=" * 50)


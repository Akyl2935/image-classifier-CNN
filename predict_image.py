"""
Simple interactive script to predict on an image.
Run: python predict_image.py
Then enter image path when prompted, or drag and drop image path.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import sys

from src.model import get_model


def predict_image(image_path, model_path='models/best_model.pth'):
    """
    Predict class for a single image and display result.
    
    Args:
        image_path: Path to image file
        model_path: Path to trained model
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Check if files exist
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found: {image_path}")
        return
    
    if not Path(model_path).exists():
        print(f"❌ Error: Model not found: {model_path}")
        print("   Please train the model first by running: python train.py")
        return
    
    # Load model
    print(f"📦 Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    model_name = checkpoint.get('model_name', 'resnet50')
    
    model = get_model(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✅ Model loaded!")
    
    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Load and display image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    print(f"🔍 Analyzing image: {Path(image_path).name}...")
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)
    
    # Map to class names
    class_names = ['Bike', 'Car']
    predicted_class = class_names[predicted.item()]
    confidence_score = confidence.item()
    
    # Display results
    print("\n" + "=" * 60)
    print("🎯 PREDICTION RESULT")
    print("=" * 60)
    print(f"📸 Image: {Path(image_path).name}")
    print(f"🏷️  Predicted Class: {predicted_class}")
    print(f"📊 Confidence: {confidence_score:.2%}")
    print(f"   (Bike: {probs[0][0].item():.2%}, Car: {probs[0][1].item():.2%})")
    print("=" * 60)
    
    # Visual display
    plt.figure(figsize=(8, 6))
    plt.imshow(image)
    plt.title(f'Prediction: {predicted_class} ({confidence_score:.2%} confidence)', 
              fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('results/prediction_result.png', dpi=150, bbox_inches='tight')
    print(f"\n💾 Result saved to: results/prediction_result.png")
    plt.show()
    
    return predicted_class, confidence_score


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚗🚲 CAR vs BIKE IMAGE CLASSIFIER")
    print("=" * 60)
    print("\nInstructions:")
    print("  - Enter the path to an image file")
    print("  - Or drag and drop an image file into this window")
    print("  - Press Enter to predict")
    print("  - Type 'quit' to exit\n")
    
    while True:
        try:
            image_path = input("📁 Enter image path (or 'quit' to exit): ").strip()
            
            if image_path.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
            
            if not image_path:
                continue
            
            # Remove quotes if user pasted with quotes
            image_path = image_path.strip('"').strip("'")
            
            print()
            predict_image(image_path)
            print("\n" + "-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again with a valid image path.\n")


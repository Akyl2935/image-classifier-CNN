"""
Simple GUI application for image classification.
Run: python predict_gui.py
Then click "Select Image" to choose an image file.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""
import torch
from torchvision import transforms
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

from src.model import get_model


class ImageClassifierApp:
    def __init__(self, root, model_path='models/best_model.pth'):
        self.root = root
        self.root.title("Car vs Bike Classifier")
        self.root.geometry("600x500")
        self.model_path = model_path
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Check if model exists
        if not Path(model_path).exists():
            messagebox.showerror(
                "Model Not Found", 
                f"Model not found at: {model_path}\n\nPlease train the model first:\npython train.py"
            )
            return
        
        self.load_model()
        self.setup_ui()
    
    def load_model(self):
        """Load the trained model."""
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            model_name = checkpoint.get('model_name', 'resnet50')
            self.model = get_model(model_name=model_name, num_classes=2, pretrained=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model = self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {e}")
    
    def setup_ui(self):
        """Create the user interface."""
        # Title
        title = tk.Label(
            self.root, 
            text="🚗 vs 🚲 Image Classifier",
            font=("Arial", 20, "bold"),
            pady=10
        )
        title.pack()
        
        # Select image button
        select_btn = tk.Button(
            self.root,
            text="📁 Select Image",
            font=("Arial", 14),
            bg="#4CAF50",
            fg="white",
            padx=20,
            pady=10,
            command=self.select_image
        )
        select_btn.pack(pady=10)
        
        # Image display area
        self.image_label = tk.Label(
            self.root,
            text="No image selected",
            bg="#f0f0f0",
            width=50,
            height=15
        )
        self.image_label.pack(pady=10, padx=20)
        
        # Result display
        self.result_label = tk.Label(
            self.root,
            text="",
            font=("Arial", 16, "bold"),
            fg="#2196F3"
        )
        self.result_label.pack(pady=10)
        
        # Instructions
        instructions = tk.Label(
            self.root,
            text="Click 'Select Image' to choose an image file\n(JPG, PNG, JPEG supported)",
            font=("Arial", 10),
            fg="gray"
        )
        instructions.pack(pady=5)
    
    def select_image(self):
        """Open file dialog to select an image."""
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.predict_image(file_path)
    
    def predict_image(self, image_path):
        """Predict class for the selected image."""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            # Resize for display (keep aspect ratio)
            display_size = (400, 300)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo  # Keep a reference
            
            # Preprocess for model
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            
            image_tensor = transform(Image.open(image_path).convert('RGB')).unsqueeze(0).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probs = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probs, 1)
            
            class_names = ['🚲 Bike', '🚗 Car']
            predicted_class = class_names[predicted.item()]
            confidence_score = confidence.item()
            
            # Display result
            bike_prob = probs[0][0].item()
            car_prob = probs[0][1].item()
            
            result_text = f"{predicted_class}\n"
            result_text += f"Confidence: {confidence_score:.1%}\n\n"
            result_text += f"Bike: {bike_prob:.1%}  |  Car: {car_prob:.1%}"
            
            self.result_label.config(text=result_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process image: {e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageClassifierApp(root)
    root.mainloop()


"""
Model architecture module for transfer learning.

Author: Akyl Abdrakhmanov
Student ID: 41984
Course: Deep Learning Lab 01
"""

import torch
import torch.nn as nn
from torchvision import models


def get_model(model_name='resnet50', num_classes=2, pretrained=True, freeze_backbone=False):
    """
    Create a transfer learning model from ImageNet pretrained weights.
    
    Args:
        model_name: 'resnet50' or 'mobilenet_v3_small'
        num_classes: Number of output classes (2 for binary)
        pretrained: Use ImageNet pretrained weights
        freeze_backbone: If True, freeze all backbone layers; only train head
    
    Returns:
        Model ready for training
    """
    if model_name == 'resnet50':
        model = models.resnet50(weights='IMAGENET1K_V2' if pretrained else None)
        
        # Replace final fully connected layer for 2 classes
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
        # Optionally freeze backbone
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
            # Unfreeze the new classifier
            for param in model.fc.parameters():
                param.requires_grad = True
                
    elif model_name == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights='IMAGENET1K_V1' if pretrained else None)
        
        # Replace classifier for 2 classes
        num_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_features, num_classes)
        
        # Optionally freeze backbone
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
            # Unfreeze classifier
            for param in model.classifier.parameters():
                param.requires_grad = True
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def freeze_backbone_layers(model, num_layers_to_unfreeze=0):
    """
    Fine-tuning helper: freeze all layers except last N.
    
    Args:
        model: PyTorch model
        num_layers_to_unfreeze: Number of final layers to keep trainable (0 = all frozen)
    """
    if isinstance(model, models.ResNet):
        layers = list(model.children())
        total_layers = len(layers)
        
        # Freeze all layers
        for param in model.parameters():
            param.requires_grad = False
        
        # Unfreeze last N layers + classifier
        if num_layers_to_unfreeze > 0:
            for layer in layers[-num_layers_to_unfreeze:]:
                for param in layer.parameters():
                    param.requires_grad = True
        
        # Always unfreeze classifier
        for param in model.fc.parameters():
            param.requires_grad = True
            
    elif 'MobileNet' in str(type(model)):
        # Freeze features
        for param in model.features.parameters():
            param.requires_grad = False
        
        # Unfreeze last N feature layers
        if num_layers_to_unfreeze > 0:
            features_list = list(model.features.children())
            for layer in features_list[-num_layers_to_unfreeze:]:
                for param in layer.parameters():
                    param.requires_grad = True
        
        # Always unfreeze classifier
        for param in model.classifier.parameters():
            param.requires_grad = True
    
    return model


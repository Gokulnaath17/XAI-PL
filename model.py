"""
Model Module for Chest X-ray Classification
Provides pretrained and custom models with XAI-compatible interfaces
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Optional, Dict
import numpy as np


class ChestXrayClassifier(nn.Module):
    """
    Chest X-ray multi-label classifier based on DenseNet121
    """
    
    def __init__(
        self,
        num_classes: int = 14,
        architecture: str = 'densenet121',
        pretrained: bool = True
    ):
        """
        Args:
            num_classes: Number of disease classes
            architecture: Backbone architecture
            pretrained: Whether to use ImageNet pretrained weights
        """
        super(ChestXrayClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.architecture = architecture
        
        # Load backbone
        if architecture == 'densenet121':
            self.backbone = models.densenet121(pretrained=pretrained)
            num_features = self.backbone.classifier.in_features
            # Replace classifier for multi-label classification
            self.backbone.classifier = nn.Linear(num_features, num_classes)
        elif architecture == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(num_features, num_classes)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        
        # Initialize classifier layer
        nn.init.xavier_uniform_(self.get_classifier_layer().weight)
        nn.init.zeros_(self.get_classifier_layer().bias)
        
    def get_classifier_layer(self) -> nn.Linear:
        """Get the final classifier layer"""
        if self.architecture == 'densenet121':
            return self.backbone.classifier
        elif self.architecture == 'resnet50':
            return self.backbone.fc
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Logits (B, num_classes)
        """
        return self.backbone(x)
    
    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get raw logits
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Logits (B, num_classes)
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions (sigmoid for multi-label)
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Probabilities (B, num_classes)
        """
        logits = self.predict_logits(x)
        return torch.sigmoid(logits)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get intermediate features before classifier
        
        Args:
            x: Input tensor (B, 3, H, W)
            
        Returns:
            Feature tensor
        """
        if self.architecture == 'densenet121':
            features = self.backbone.features(x)
            out = torch.nn.functional.relu(features, inplace=True)
            out = torch.nn.functional.adaptive_avg_pool2d(out, (1, 1))
            return torch.flatten(out, 1)
        elif self.architecture == 'resnet50':
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            x = self.backbone.layer4(x)
            x = self.backbone.avgpool(x)
            return torch.flatten(x, 1)


def load_model(
    checkpoint_path: Optional[str] = None,
    num_classes: int = 14,
    architecture: str = 'densenet121',
    device: str = 'cuda'
) -> ChestXrayClassifier:
    """
    Load model with optional checkpoint
    
    Args:
        checkpoint_path: Path to model checkpoint
        num_classes: Number of classes
        architecture: Model architecture
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    model = ChestXrayClassifier(
        num_classes=num_classes,
        architecture=architecture,
        pretrained=(checkpoint_path is None)
    )
    
    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model


def randomize_model_parameters(
    model: ChestXrayClassifier,
    mode: str = 'all'
) -> ChestXrayClassifier:
    """
    Randomize model parameters for sanity checks
    
    Args:
        model: Model to randomize
        mode: Randomization mode ('all', 'last_block', 'last_layer')
        
    Returns:
        Model with randomized parameters
    """
    model_copy = type(model)(
        num_classes=model.num_classes,
        architecture=model.architecture,
        pretrained=False
    )
    
    if mode == 'all':
        # Keep random initialization
        pass
    elif mode == 'last_block':
        # Copy all parameters except last block
        model_copy.load_state_dict(model.state_dict())
        if model.architecture == 'densenet121':
            # Reinitialize last dense block
            for module in model_copy.backbone.features.denseblock4.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)
        # Reinitialize classifier
        nn.init.xavier_uniform_(model_copy.get_classifier_layer().weight)
        nn.init.zeros_(model_copy.get_classifier_layer().bias)
    elif mode == 'last_layer':
        # Copy all parameters except classifier
        model_copy.load_state_dict(model.state_dict())
        nn.init.xavier_uniform_(model_copy.get_classifier_layer().weight)
        nn.init.zeros_(model_copy.get_classifier_layer().bias)
    else:
        raise ValueError(f"Unknown randomization mode: {mode}")
    
    return model_copy


def get_target_layer(model: ChestXrayClassifier) -> nn.Module:
    """
    Get the target layer for gradient-based XAI methods
    
    Args:
        model: Model instance
        
    Returns:
        Target layer module
    """
    if model.architecture == 'densenet121':
        return model.backbone.features.denseblock4
    elif model.architecture == 'resnet50':
        return model.backbone.layer4
    else:
        raise ValueError(f"Unknown architecture: {model.architecture}")


class ModelWrapper:
    """
    Wrapper class for model with utility functions
    """
    
    def __init__(self, model: ChestXrayClassifier, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def predict(
        self,
        images: torch.Tensor,
        return_probs: bool = True
    ) -> torch.Tensor:
        """
        Make predictions
        
        Args:
            images: Input images (B, 3, H, W)
            return_probs: Return probabilities instead of logits
            
        Returns:
            Predictions
        """
        images = images.to(self.device)
        
        with torch.no_grad():
            logits = self.model(images)
            if return_probs:
                return torch.sigmoid(logits)
            return logits
    
    def predict_single(
        self,
        image: torch.Tensor,
        class_idx: Optional[int] = None,
        return_probs: bool = True
    ) -> Tuple[torch.Tensor, int]:
        """
        Predict for single image
        
        Args:
            image: Input image (3, H, W) or (1, 3, H, W)
            class_idx: Target class index (if None, use max prediction)
            return_probs: Return probabilities instead of logits
            
        Returns:
            Tuple of (predictions, target_class_idx)
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        predictions = self.predict(image, return_probs=return_probs)
        
        if class_idx is None:
            # Use class with highest prediction
            class_idx = predictions[0].argmax().item()
        
        return predictions, class_idx
    
    def get_layer(self, layer_name: str) -> nn.Module:
        """
        Get a specific layer by name
        
        Args:
            layer_name: Name of the layer
            
        Returns:
            Layer module
        """
        parts = layer_name.split('.')
        module = self.model.backbone
        for part in parts:
            module = getattr(module, part)
        return module


if __name__ == "__main__":
    # Test model
    print("Testing ChestXrayClassifier...")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model = ChestXrayClassifier(num_classes=14, architecture='densenet121', pretrained=True)
    model = model.to(device)
    model.eval()
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    
    with torch.no_grad():
        logits = model(dummy_input)
        probs = model.predict_probs(dummy_input)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Probs shape: {probs.shape}")
    print(f"Probs range: [{probs.min().item():.3f}, {probs.max().item():.3f}]")
    
    # Test randomization
    print("\nTesting parameter randomization...")
    randomized_model = randomize_model_parameters(model, mode='last_layer')
    
    with torch.no_grad():
        logits_orig = model(dummy_input)
        logits_rand = randomized_model(dummy_input)
    
    print(f"Logits difference (L2): {(logits_orig - logits_rand).pow(2).sum().sqrt().item():.3f}")
    
    print("\nModel test successful!")

"""
XAI Methods Module
Implements multiple explanation methods with unified interface
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Callable, Tuple
from abc import ABC, abstractmethod

# Captum imports
try:
    from captum.attr import IntegratedGradients, Occlusion, Saliency
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    print("Warning: Captum not available. Some XAI methods will not work.")


class XAIMethod(ABC):
    """Base class for XAI methods"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    @abstractmethod
    def generate_heatmap(
        self,
        image: torch.Tensor,
        class_idx: int
    ) -> np.ndarray:
        """
        Generate attribution heatmap
        
        Args:
            image: Input image (1, 3, H, W) or (3, H, W)
            class_idx: Target class index
            
        Returns:
            Normalized heatmap (H, W) in range [0, 1]
        """
        pass
    
    def normalize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        """Normalize heatmap to [0, 1] range"""
        heatmap = np.maximum(heatmap, 0)  # ReLU
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        return heatmap


class GradCAM(XAIMethod):
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: str = 'cuda'
    ):
        super().__init__(model, device)
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_heatmap(
        self,
        image: torch.Tensor,
        class_idx: int
    ) -> np.ndarray:
        """Generate Grad-CAM heatmap"""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        image.requires_grad = True
        
        # Forward pass
        output = self.model(image)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        class_score = output[0, class_idx]
        class_score.backward()
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination
        cam = torch.zeros(activations.shape[1:], device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = F.relu(cam)
        
        # Resize to input size
        cam = cam.cpu().numpy()
        cam = self._resize_cam(cam, image.shape[2:])
        
        return self.normalize_heatmap(cam)
    
    def _resize_cam(self, cam: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize CAM to target size"""
        from scipy.ndimage import zoom
        zoom_factors = (target_size[0] / cam.shape[0], target_size[1] / cam.shape[1])
        cam = zoom(cam, zoom_factors, order=1)
        return cam


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++: Improved version with better localization
    """
    
    def generate_heatmap(
        self,
        image: torch.Tensor,
        class_idx: int
    ) -> np.ndarray:
        """Generate Grad-CAM++ heatmap"""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        image.requires_grad = True
        
        # Forward pass
        output = self.model(image)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        class_score = output[0, class_idx]
        class_score.backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Compute alpha weights (Grad-CAM++ modification)
        numerator = gradients.pow(2)
        denominator = 2 * gradients.pow(2) + \
                     (activations * gradients.pow(3)).sum(dim=(1, 2), keepdim=True)
        denominator = torch.where(
            denominator != 0.0,
            denominator,
            torch.ones_like(denominator)
        )
        alpha = numerator / denominator
        
        # Weighted combination
        weights = (alpha * F.relu(gradients)).sum(dim=(1, 2))
        
        cam = torch.zeros(activations.shape[1:], device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = F.relu(cam)
        
        # Resize to input size
        cam = cam.cpu().numpy()
        cam = self._resize_cam(cam, image.shape[2:])
        
        return self.normalize_heatmap(cam)


class ScoreCAM(XAIMethod):
    """
    Score-CAM: Score-weighted Class Activation Mapping
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        device: str = 'cuda',
        batch_size: int = 16
    ):
        super().__init__(model, device)
        self.target_layer = target_layer
        self.batch_size = batch_size
        self.activations = None
        
        # Register hook
        self.target_layer.register_forward_hook(self._save_activation)
    
    def _save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def generate_heatmap(
        self,
        image: torch.Tensor,
        class_idx: int
    ) -> np.ndarray:
        """Generate Score-CAM heatmap"""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        
        # Forward pass to get activations
        with torch.no_grad():
            _ = self.model(image)
        
        activations = self.activations[0]  # (C, H, W)
        
        # Upsample activations to input size
        upsampled_activations = F.interpolate(
            activations.unsqueeze(0),
            size=image.shape[2:],
            mode='bilinear',
            align_corners=False
        )[0]  # (C, H, W)
        
        # Normalize each activation map
        normalized_acts = []
        for act in upsampled_activations:
            act_min = act.min()
            act_max = act.max()
            if act_max - act_min > 0:
                normalized_acts.append((act - act_min) / (act_max - act_min))
            else:
                normalized_acts.append(torch.zeros_like(act))
        normalized_acts = torch.stack(normalized_acts)
        
        # Compute scores by masking input with each activation
        num_channels = normalized_acts.shape[0]
        scores = []
        
        for i in range(0, num_channels, self.batch_size):
            batch_acts = normalized_acts[i:i+self.batch_size]
            
            # Mask input image
            masked_images = image * batch_acts.unsqueeze(1)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(masked_images)
                batch_scores = torch.sigmoid(outputs[:, class_idx])
            
            scores.append(batch_scores)
        
        scores = torch.cat(scores)
        
        # Weight activation maps by scores
        weights = F.softmax(scores, dim=0)
        
        cam = torch.zeros(activations.shape[1:], device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU
        cam = F.relu(cam)
        
        # Resize to input size
        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=image.shape[2:],
            mode='bilinear',
            align_corners=False
        )[0, 0]
        
        cam = cam.cpu().numpy()
        return self.normalize_heatmap(cam)


class IntegratedGradientsMethod(XAIMethod):
    """
    Integrated Gradients
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda',
        n_steps: int = 50,
        baseline: str = 'black'
    ):
        super().__init__(model, device)
        
        if not CAPTUM_AVAILABLE:
            raise ImportError("Captum is required for Integrated Gradients")
        
        self.n_steps = n_steps
        self.baseline_type = baseline
        
        # Wrapper function for Captum
        def model_forward(x):
            return self.model(x)
        
        self.ig = IntegratedGradients(model_forward)
    
    def _get_baseline(self, image: torch.Tensor) -> torch.Tensor:
        """Get baseline image"""
        if self.baseline_type == 'black':
            return torch.zeros_like(image)
        elif self.baseline_type == 'white':
            return torch.ones_like(image)
        elif self.baseline_type == 'gaussian':
            return torch.randn_like(image) * 0.1
        else:
            raise ValueError(f"Unknown baseline type: {self.baseline_type}")
    
    def generate_heatmap(
        self,
        image: torch.Tensor,
        class_idx: int
    ) -> np.ndarray:
        """Generate Integrated Gradients heatmap"""
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        baseline = self._get_baseline(image)
        
        # Compute attributions
        attributions = self.ig.attribute(
            image,
            baselines=baseline,
            target=class_idx,
            n_steps=self.n_steps
        )
        
        # Aggregate over channels
        attribution_map = attributions[0].abs().sum(dim=0)
        attribution_map = attribution_map.cpu().numpy()
        
        return self.normalize_heatmap(attribution_map)


class XAIMethodFactory:
    """
    Factory class for creating XAI methods
    """
    
    @staticmethod
    def create_method(
        method_name: str,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        device: str = 'cuda',
        **kwargs
    ) -> XAIMethod:
        """
        Create XAI method by name
        
        Args:
            method_name: Name of the method
            model: Model to explain
            target_layer: Target layer for gradient-based methods
            device: Device to use
            **kwargs: Additional arguments for specific methods
            
        Returns:
            XAI method instance
        """
        method_name = method_name.lower().replace('-', '').replace('_', '')
        
        if method_name == 'gradcam':
            if target_layer is None:
                raise ValueError("target_layer required for Grad-CAM")
            return GradCAM(model, target_layer, device)
        
        elif method_name == 'gradcam++' or method_name == 'gradcamplusplus':
            if target_layer is None:
                raise ValueError("target_layer required for Grad-CAM++")
            return GradCAMPlusPlus(model, target_layer, device)
        
        elif method_name == 'scorecam':
            if target_layer is None:
                raise ValueError("target_layer required for Score-CAM")
            batch_size = kwargs.get('batch_size', 16)
            return ScoreCAM(model, target_layer, device, batch_size)
        
        elif method_name == 'integratedgradients' or method_name == 'ig':
            n_steps = kwargs.get('n_steps', 50)
            baseline = kwargs.get('baseline', 'black')
            return IntegratedGradientsMethod(model, device, n_steps, baseline)
        
        else:
            raise ValueError(f"Unknown XAI method: {method_name}")


def generate_heatmap(
    method_name: str,
    model: nn.Module,
    image: torch.Tensor,
    class_idx: int,
    target_layer: Optional[nn.Module] = None,
    device: str = 'cuda',
    **kwargs
) -> np.ndarray:
    """
    Convenience function to generate heatmap
    
    Args:
        method_name: Name of XAI method
        model: Model to explain
        image: Input image
        class_idx: Target class
        target_layer: Target layer for gradient methods
        device: Device to use
        **kwargs: Additional method-specific arguments
        
    Returns:
        Normalized heatmap (H, W) in [0, 1]
    """
    method = XAIMethodFactory.create_method(
        method_name, model, target_layer, device, **kwargs
    )
    return method.generate_heatmap(image, class_idx)


if __name__ == "__main__":
    # Test XAI methods
    print("Testing XAI Methods...")
    
    from model import ChestXrayClassifier, get_target_layer
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model = ChestXrayClassifier(num_classes=14, pretrained=True)
    model = model.to(device)
    model.eval()
    
    target_layer = get_target_layer(model)
    
    # Create dummy input
    dummy_image = torch.randn(1, 3, 224, 224).to(device)
    
    # Test each method
    methods = ['gradcam', 'gradcam++', 'scorecam']
    if CAPTUM_AVAILABLE:
        methods.append('integrated_gradients')
    
    for method_name in methods:
        print(f"\nTesting {method_name}...")
        try:
            heatmap = generate_heatmap(
                method_name,
                model,
                dummy_image,
                class_idx=0,
                target_layer=target_layer,
                device=device
            )
            print(f"  Heatmap shape: {heatmap.shape}")
            print(f"  Heatmap range: [{heatmap.min():.3f}, {heatmap.max():.3f}]")
            print(f"  ✓ {method_name} successful")
        except Exception as e:
            print(f"  ✗ {method_name} failed: {e}")
    
    print("\nXAI methods test complete!")

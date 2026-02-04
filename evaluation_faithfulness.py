"""
Faithfulness Evaluation Module
Implements deletion and insertion tests for XAI methods
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
from tqdm import tqdm

from metrics import (
    compute_deletion_curve,
    compute_insertion_curve,
    compute_auc_score,
    MetricsAggregator
)


class FaithfulnessEvaluator:
    """
    Evaluates faithfulness of explanations using deletion and insertion tests
    """
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: str = 'cuda',
        num_steps: int = 224,
        verbose: bool = True
    ):
        """
        Args:
            model: Classification model
            device: Device to use
            num_steps: Number of steps for deletion/insertion
            verbose: Whether to print progress
        """
        self.model = model
        self.device = device
        self.num_steps = num_steps
        self.verbose = verbose
        
        self.model.to(device)
        self.model.eval()
    
    def evaluate_deletion(
        self,
        image: torch.Tensor,
        heatmap: np.ndarray,
        class_idx: int
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluate deletion test
        
        Args:
            image: Input image (1, 3, H, W) or (3, H, W)
            heatmap: Attribution heatmap (H, W)
            class_idx: Target class index
            
        Returns:
            Tuple of (auc_score, deletion_points, scores)
        """
        deletion_points, scores = compute_deletion_curve(
            self.model,
            image,
            heatmap,
            class_idx,
            num_steps=self.num_steps,
            device=self.device
        )
        
        # Compute AUC (lower is better for deletion)
        auc_score = compute_auc_score(deletion_points, scores)
        
        return auc_score, deletion_points, scores
    
    def evaluate_insertion(
        self,
        image: torch.Tensor,
        heatmap: np.ndarray,
        class_idx: int
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Evaluate insertion test
        
        Args:
            image: Input image (1, 3, H, W) or (3, H, W)
            heatmap: Attribution heatmap (H, W)
            class_idx: Target class index
            
        Returns:
            Tuple of (auc_score, insertion_points, scores)
        """
        insertion_points, scores = compute_insertion_curve(
            self.model,
            image,
            heatmap,
            class_idx,
            num_steps=self.num_steps,
            device=self.device
        )
        
        # Compute AUC (higher is better for insertion)
        auc_score = compute_auc_score(insertion_points, scores)
        
        return auc_score, insertion_points, scores
    
    def evaluate_sample(
        self,
        image: torch.Tensor,
        heatmap: np.ndarray,
        class_idx: int
    ) -> Dict[str, float]:
        """
        Evaluate both deletion and insertion for a single sample
        
        Args:
            image: Input image
            heatmap: Attribution heatmap
            class_idx: Target class index
            
        Returns:
            Dictionary with metrics
        """
        # Deletion test
        del_auc, del_points, del_scores = self.evaluate_deletion(
            image, heatmap, class_idx
        )
        
        # Insertion test
        ins_auc, ins_points, ins_scores = self.evaluate_insertion(
            image, heatmap, class_idx
        )
        
        return {
            'deletion_auc': del_auc,
            'insertion_auc': ins_auc,
            'deletion_curve': (del_points, del_scores),
            'insertion_curve': (ins_points, ins_scores)
        }
    
    def evaluate_dataset(
        self,
        images: torch.Tensor,
        heatmaps: np.ndarray,
        class_indices: np.ndarray
    ) -> Dict[str, any]:
        """
        Evaluate faithfulness across dataset
        
        Args:
            images: Batch of images (N, 3, H, W)
            heatmaps: Batch of heatmaps (N, H, W)
            class_indices: Target class indices (N,)
            
        Returns:
            Dictionary with aggregated metrics
        """
        aggregator = MetricsAggregator()
        
        all_deletion_curves = []
        all_insertion_curves = []
        
        iterator = tqdm(range(len(images)), desc="Evaluating faithfulness") if self.verbose else range(len(images))
        
        for i in iterator:
            image = images[i:i+1]
            heatmap = heatmaps[i]
            class_idx = class_indices[i]
            
            results = self.evaluate_sample(image, heatmap, class_idx)
            
            aggregator.add_sample(
                deletion_auc=results['deletion_auc'],
                insertion_auc=results['insertion_auc']
            )
            
            all_deletion_curves.append(results['deletion_curve'])
            all_insertion_curves.append(results['insertion_curve'])
        
        # Compute statistics
        stats = aggregator.compute_statistics()
        
        return {
            'statistics': stats,
            'deletion_curves': all_deletion_curves,
            'insertion_curves': all_insertion_curves,
            'raw_metrics': aggregator.get_raw_values()
        }


def evaluate_faithfulness(
    model: torch.nn.Module,
    images: torch.Tensor,
    heatmaps: np.ndarray,
    class_indices: np.ndarray,
    device: str = 'cuda',
    num_steps: int = 224,
    verbose: bool = True
) -> Dict[str, any]:
    """
    Convenience function to evaluate faithfulness
    
    Args:
        model: Classification model
        images: Batch of images (N, 3, H, W)
        heatmaps: Batch of heatmaps (N, H, W)
        class_indices: Target class indices (N,)
        device: Device to use
        num_steps: Number of steps
        verbose: Print progress
        
    Returns:
        Evaluation results
    """
    evaluator = FaithfulnessEvaluator(
        model=model,
        device=device,
        num_steps=num_steps,
        verbose=verbose
    )
    
    return evaluator.evaluate_dataset(images, heatmaps, class_indices)


if __name__ == "__main__":
    # Test faithfulness evaluation
    print("Testing Faithfulness Evaluation...")
    
    from model import ChestXrayClassifier
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model = ChestXrayClassifier(num_classes=14, pretrained=True)
    model = model.to(device)
    model.eval()
    
    # Create synthetic data
    num_samples = 5
    images = torch.randn(num_samples, 3, 224, 224).to(device)
    heatmaps = np.random.rand(num_samples, 224, 224)
    class_indices = np.random.randint(0, 14, size=num_samples)
    
    # Normalize heatmaps
    for i in range(num_samples):
        heatmaps[i] = heatmaps[i] / heatmaps[i].max()
    
    # Evaluate
    evaluator = FaithfulnessEvaluator(
        model=model,
        device=device,
        num_steps=50,  # Use fewer steps for testing
        verbose=True
    )
    
    results = evaluator.evaluate_dataset(images, heatmaps, class_indices)
    
    print("\nResults:")
    for key, value in results['statistics'].items():
        print(f"  {key}: {value:.4f}")
    
    print("\nFaithfulness evaluation test successful!")

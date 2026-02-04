"""
Explanation Quality Evaluation Module
Implements sparsity and stability tests
"""

import torch
import numpy as np
from typing import Dict, List, Callable, Optional
from tqdm import tqdm

from metrics import (
    compute_sparsity,
    compute_gini_coefficient,
    compute_stability,
    MetricsAggregator
)


class QualityEvaluator:
    """
    Evaluates explanation quality (sparsity and stability)
    """
    
    def __init__(
        self,
        sparsity_threshold: float = 0.5,
        stability_noise_std: float = 0.1,
        stability_samples: int = 5,
        stability_metric: str = 'ssim',
        verbose: bool = True
    ):
        """
        Args:
            sparsity_threshold: Threshold for sparsity computation
            stability_noise_std: Standard deviation of noise for stability test
            stability_samples: Number of noisy samples to test
            stability_metric: Metric for stability ('ssim', 'spearman', etc.)
            verbose: Whether to print progress
        """
        self.sparsity_threshold = sparsity_threshold
        self.stability_noise_std = stability_noise_std
        self.stability_samples = stability_samples
        self.stability_metric = stability_metric
        self.verbose = verbose
    
    def evaluate_sparsity(
        self,
        heatmap: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate sparsity of explanation
        
        Args:
            heatmap: Attribution heatmap (H, W)
            
        Returns:
            Dictionary with sparsity metrics
        """
        # Threshold-based sparsity
        sparsity = compute_sparsity(heatmap, threshold=self.sparsity_threshold)
        
        # Gini coefficient (alternative measure)
        gini = compute_gini_coefficient(heatmap)
        
        # L1 norm (normalized)
        l1_norm = np.abs(heatmap).sum() / heatmap.size
        
        return {
            'sparsity': sparsity,
            'gini': gini,
            'l1_norm': l1_norm
        }
    
    def evaluate_stability(
        self,
        image: torch.Tensor,
        heatmap_generator: Callable,
        class_idx: int
    ) -> Dict[str, float]:
        """
        Evaluate stability of explanation under input perturbations
        
        Args:
            image: Input image (1, 3, H, W) or (3, H, W)
            heatmap_generator: Function that takes image and class_idx, returns heatmap
            class_idx: Target class index
            
        Returns:
            Dictionary with stability metrics
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        # Generate original heatmap
        original_heatmap = heatmap_generator(image, class_idx)
        
        # Generate heatmaps for noisy inputs
        stability_scores = []
        
        for _ in range(self.stability_samples):
            # Add Gaussian noise
            noise = torch.randn_like(image) * self.stability_noise_std
            noisy_image = image + noise
            
            # Generate heatmap for noisy input
            noisy_heatmap = heatmap_generator(noisy_image, class_idx)
            
            # Compute similarity
            similarity = compute_stability(
                original_heatmap,
                noisy_heatmap,
                metric=self.stability_metric
            )
            stability_scores.append(similarity)
        
        return {
            f'stability_{self.stability_metric}': np.mean(stability_scores),
            f'stability_{self.stability_metric}_std': np.std(stability_scores)
        }
    
    def evaluate_sample(
        self,
        heatmap: np.ndarray,
        image: Optional[torch.Tensor] = None,
        heatmap_generator: Optional[Callable] = None,
        class_idx: Optional[int] = None,
        evaluate_stability: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate quality for a single sample
        
        Args:
            heatmap: Attribution heatmap (H, W)
            image: Input image (for stability test)
            heatmap_generator: Function to generate heatmaps (for stability test)
            class_idx: Target class index (for stability test)
            evaluate_stability: Whether to evaluate stability
            
        Returns:
            Dictionary with quality metrics
        """
        results = {}
        
        # Sparsity evaluation
        sparsity_results = self.evaluate_sparsity(heatmap)
        results.update(sparsity_results)
        
        # Stability evaluation (if requested and possible)
        if evaluate_stability and image is not None and heatmap_generator is not None:
            stability_results = self.evaluate_stability(
                image, heatmap_generator, class_idx
            )
            results.update(stability_results)
        
        return results
    
    def evaluate_dataset(
        self,
        heatmaps: np.ndarray,
        images: Optional[torch.Tensor] = None,
        heatmap_generator: Optional[Callable] = None,
        class_indices: Optional[np.ndarray] = None,
        evaluate_stability: bool = False
    ) -> Dict[str, any]:
        """
        Evaluate quality across dataset
        
        Args:
            heatmaps: Batch of heatmaps (N, H, W)
            images: Batch of images (N, 3, H, W) - for stability
            heatmap_generator: Function to generate heatmaps - for stability
            class_indices: Target class indices (N,) - for stability
            evaluate_stability: Whether to evaluate stability
            
        Returns:
            Dictionary with aggregated metrics
        """
        aggregator = MetricsAggregator()
        
        all_results = []
        
        iterator = tqdm(range(len(heatmaps)), desc="Evaluating quality") if self.verbose else range(len(heatmaps))
        
        for i in iterator:
            heatmap = heatmaps[i]
            
            # Prepare stability inputs if needed
            image = images[i:i+1] if (evaluate_stability and images is not None) else None
            class_idx = class_indices[i] if (evaluate_stability and class_indices is not None) else None
            
            results = self.evaluate_sample(
                heatmap,
                image=image,
                heatmap_generator=heatmap_generator,
                class_idx=class_idx,
                evaluate_stability=evaluate_stability
            )
            
            all_results.append(results)
            
            # Add to aggregator
            aggregator.add_sample(**results)
        
        # Compute statistics
        stats = aggregator.compute_statistics()
        
        return {
            'statistics': stats,
            'all_results': all_results,
            'raw_metrics': aggregator.get_raw_values()
        }


def evaluate_quality(
    heatmaps: np.ndarray,
    images: Optional[torch.Tensor] = None,
    heatmap_generator: Optional[Callable] = None,
    class_indices: Optional[np.ndarray] = None,
    sparsity_threshold: float = 0.5,
    stability_noise_std: float = 0.1,
    stability_samples: int = 5,
    stability_metric: str = 'ssim',
    evaluate_stability: bool = False,
    verbose: bool = True
) -> Dict[str, any]:
    """
    Convenience function to evaluate explanation quality
    
    Args:
        heatmaps: Batch of heatmaps
        images: Batch of images (for stability)
        heatmap_generator: Function to generate heatmaps (for stability)
        class_indices: Target class indices (for stability)
        sparsity_threshold: Threshold for sparsity
        stability_noise_std: Noise std for stability
        stability_samples: Number of stability samples
        stability_metric: Stability metric
        evaluate_stability: Whether to evaluate stability
        verbose: Print progress
        
    Returns:
        Evaluation results
    """
    evaluator = QualityEvaluator(
        sparsity_threshold=sparsity_threshold,
        stability_noise_std=stability_noise_std,
        stability_samples=stability_samples,
        stability_metric=stability_metric,
        verbose=verbose
    )
    
    return evaluator.evaluate_dataset(
        heatmaps,
        images=images,
        heatmap_generator=heatmap_generator,
        class_indices=class_indices,
        evaluate_stability=evaluate_stability
    )


if __name__ == "__main__":
    # Test quality evaluation
    print("Testing Quality Evaluation...")
    
    # Create synthetic data
    num_samples = 10
    heatmaps = np.random.rand(num_samples, 224, 224)
    
    # Normalize heatmaps
    for i in range(num_samples):
        heatmaps[i] = heatmaps[i] / heatmaps[i].max()
    
    # Make some heatmaps more focused (sparse)
    for i in range(0, num_samples, 2):
        mask = np.random.rand(224, 224) > 0.7
        heatmaps[i] = heatmaps[i] * mask
        if heatmaps[i].max() > 0:
            heatmaps[i] = heatmaps[i] / heatmaps[i].max()
    
    # Evaluate sparsity only
    evaluator = QualityEvaluator(
        sparsity_threshold=0.5,
        verbose=True
    )
    
    results = evaluator.evaluate_dataset(
        heatmaps,
        evaluate_stability=False
    )
    
    print("\nSparsity Results:")
    for key, value in results['statistics'].items():
        if 'sparsity' in key or 'gini' in key or 'l1' in key:
            print(f"  {key}: {value:.4f}")
    
    # Test with stability (using dummy generator)
    print("\nTesting with stability evaluation...")
    
    images = torch.randn(num_samples, 3, 224, 224)
    class_indices = np.random.randint(0, 14, size=num_samples)
    
    def dummy_generator(image, class_idx):
        # Return random heatmap for testing
        return np.random.rand(224, 224)
    
    results_with_stability = evaluator.evaluate_dataset(
        heatmaps,
        images=images,
        heatmap_generator=dummy_generator,
        class_indices=class_indices,
        evaluate_stability=True
    )
    
    print("\nResults with Stability:")
    for key, value in results_with_stability['statistics'].items():
        if 'stability' in key:
            print(f"  {key}: {value:.4f}")
    
    print("\nQuality evaluation test successful!")

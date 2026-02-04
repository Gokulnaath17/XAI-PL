"""
Sanity Checks Module
Implements model parameter randomization tests
"""

import torch
import numpy as np
from typing import Dict, List, Callable
from tqdm import tqdm

from model import ChestXrayClassifier, randomize_model_parameters
from metrics import compute_stability


class SanityChecker:
    """
    Performs sanity checks on XAI methods using model randomization
    """
    
    def __init__(
        self,
        model: ChestXrayClassifier,
        device: str = 'cuda',
        randomization_modes: List[str] = ['all', 'last_block', 'last_layer'],
        num_trials: int = 3,
        similarity_metric: str = 'spearman',
        verbose: bool = True
    ):
        """
        Args:
            model: Original trained model
            device: Device to use
            randomization_modes: List of randomization modes to test
            num_trials: Number of trials per mode
            similarity_metric: Metric to measure heatmap similarity
            verbose: Whether to print progress
        """
        self.original_model = model
        self.device = device
        self.randomization_modes = randomization_modes
        self.num_trials = num_trials
        self.similarity_metric = similarity_metric
        self.verbose = verbose
        
        self.original_model.to(device)
        self.original_model.eval()
    
    def test_randomization(
        self,
        image: torch.Tensor,
        class_idx: int,
        heatmap_generator: Callable,
        mode: str = 'all'
    ) -> Dict[str, float]:
        """
        Test effect of model randomization on explanations
        
        Args:
            image: Input image (1, 3, H, W) or (3, H, W)
            class_idx: Target class index
            heatmap_generator: Function(model, image, class_idx) -> heatmap
            mode: Randomization mode
            
        Returns:
            Dictionary with similarity scores
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        
        # Generate heatmap with original model
        original_heatmap = heatmap_generator(self.original_model, image, class_idx)
        
        # Generate heatmaps with randomized models
        similarities = []
        
        for trial in range(self.num_trials):
            # Create randomized model
            randomized_model = randomize_model_parameters(
                self.original_model,
                mode=mode
            )
            randomized_model.to(self.device)
            randomized_model.eval()
            
            # Generate heatmap with randomized model
            randomized_heatmap = heatmap_generator(randomized_model, image, class_idx)
            
            # Compute similarity
            similarity = compute_stability(
                original_heatmap,
                randomized_heatmap,
                metric=self.similarity_metric
            )
            similarities.append(similarity)
            
            # Clean up
            del randomized_model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return {
            f'similarity_{mode}': np.mean(similarities),
            f'similarity_{mode}_std': np.std(similarities)
        }
    
    def evaluate_sample(
        self,
        image: torch.Tensor,
        class_idx: int,
        heatmap_generator: Callable
    ) -> Dict[str, float]:
        """
        Evaluate sanity check for a single sample
        
        Args:
            image: Input image
            class_idx: Target class index
            heatmap_generator: Function to generate heatmaps
            
        Returns:
            Dictionary with results for all randomization modes
        """
        results = {}
        
        for mode in self.randomization_modes:
            mode_results = self.test_randomization(
                image, class_idx, heatmap_generator, mode
            )
            results.update(mode_results)
        
        return results
    
    def evaluate_dataset(
        self,
        images: torch.Tensor,
        class_indices: np.ndarray,
        heatmap_generator: Callable
    ) -> Dict[str, any]:
        """
        Evaluate sanity checks across dataset
        
        Args:
            images: Batch of images (N, 3, H, W)
            class_indices: Target class indices (N,)
            heatmap_generator: Function to generate heatmaps
            
        Returns:
            Dictionary with aggregated results
        """
        all_results = []
        
        # Collect results per mode
        mode_similarities = {mode: [] for mode in self.randomization_modes}
        
        iterator = tqdm(range(len(images)), desc="Running sanity checks") if self.verbose else range(len(images))
        
        for i in iterator:
            image = images[i:i+1]
            class_idx = class_indices[i]
            
            results = self.evaluate_sample(image, class_idx, heatmap_generator)
            all_results.append(results)
            
            # Aggregate by mode
            for mode in self.randomization_modes:
                similarity_key = f'similarity_{mode}'
                if similarity_key in results:
                    mode_similarities[mode].append(results[similarity_key])
        
        # Compute statistics
        stats = {}
        for mode in self.randomization_modes:
            similarities = mode_similarities[mode]
            if len(similarities) > 0:
                stats[f'similarity_{mode}_mean'] = np.mean(similarities)
                stats[f'similarity_{mode}_std'] = np.std(similarities)
                stats[f'similarity_{mode}_median'] = np.median(similarities)
        
        return {
            'statistics': stats,
            'all_results': all_results,
            'mode_similarities': mode_similarities
        }
    
    def interpret_results(self, stats: Dict[str, float]) -> Dict[str, str]:
        """
        Interpret sanity check results
        
        Args:
            stats: Statistics from evaluation
            
        Returns:
            Dictionary with interpretations
        """
        interpretations = {}
        
        for mode in self.randomization_modes:
            mean_key = f'similarity_{mode}_mean'
            if mean_key in stats:
                similarity = stats[mean_key]
                
                # Good XAI: similarity should decrease with randomization
                # Thresholds are heuristic
                if similarity > 0.7:
                    interpretation = "FAIL: High similarity - method may not depend on learned parameters"
                elif similarity > 0.5:
                    interpretation = "WARN: Moderate similarity - method partially depends on parameters"
                else:
                    interpretation = "PASS: Low similarity - method properly depends on learned parameters"
                
                interpretations[mode] = interpretation
        
        return interpretations


def run_sanity_checks(
    model: ChestXrayClassifier,
    images: torch.Tensor,
    class_indices: np.ndarray,
    heatmap_generator: Callable,
    device: str = 'cuda',
    randomization_modes: List[str] = ['all', 'last_block', 'last_layer'],
    num_trials: int = 3,
    similarity_metric: str = 'spearman',
    verbose: bool = True
) -> Dict[str, any]:
    """
    Convenience function to run sanity checks
    
    Args:
        model: Original trained model
        images: Batch of images
        class_indices: Target class indices
        heatmap_generator: Function to generate heatmaps
        device: Device to use
        randomization_modes: Randomization modes to test
        num_trials: Number of trials per mode
        similarity_metric: Similarity metric
        verbose: Print progress
        
    Returns:
        Sanity check results
    """
    checker = SanityChecker(
        model=model,
        device=device,
        randomization_modes=randomization_modes,
        num_trials=num_trials,
        similarity_metric=similarity_metric,
        verbose=verbose
    )
    
    results = checker.evaluate_dataset(images, class_indices, heatmap_generator)
    
    # Add interpretations
    results['interpretations'] = checker.interpret_results(results['statistics'])
    
    return results


if __name__ == "__main__":
    # Test sanity checks
    print("Testing Sanity Checks...")
    
    from model import ChestXrayClassifier, get_target_layer
    from xai_methods import generate_heatmap
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create model
    model = ChestXrayClassifier(num_classes=14, pretrained=True)
    model = model.to(device)
    model.eval()
    
    target_layer = get_target_layer(model)
    
    # Create synthetic data
    num_samples = 3  # Use fewer samples for testing
    images = torch.randn(num_samples, 3, 224, 224).to(device)
    class_indices = np.random.randint(0, 14, size=num_samples)
    
    # Define heatmap generator
    def heatmap_gen(model, image, class_idx):
        return generate_heatmap(
            'gradcam',
            model,
            image,
            class_idx,
            target_layer=get_target_layer(model),
            device=device
        )
    
    # Run sanity checks
    checker = SanityChecker(
        model=model,
        device=device,
        randomization_modes=['last_layer'],  # Test only one mode for speed
        num_trials=2,
        verbose=True
    )
    
    results = checker.evaluate_dataset(images, class_indices, heatmap_gen)
    
    print("\nResults:")
    for key, value in results['statistics'].items():
        print(f"  {key}: {value:.4f}")
    
    # Interpret results
    interpretations = checker.interpret_results(results['statistics'])
    print("\nInterpretations:")
    for mode, interpretation in interpretations.items():
        print(f"  {mode}: {interpretation}")
    
    print("\nSanity checks test successful!")

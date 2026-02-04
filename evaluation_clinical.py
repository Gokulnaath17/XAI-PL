"""
Clinical Relevance Evaluation Module
Implements localization tests using bounding box annotations
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

from metrics import (
    pointing_game,
    compute_mass_accuracy,
    compute_localization_accuracy,
    MetricsAggregator
)


class ClinicalRelevanceEvaluator:
    """
    Evaluates clinical relevance of explanations using ground truth annotations
    """
    
    def __init__(
        self,
        tolerance: int = 15,
        verbose: bool = True
    ):
        """
        Args:
            tolerance: Tolerance in pixels for pointing game
            verbose: Whether to print progress
        """
        self.tolerance = tolerance
        self.verbose = verbose
    
    def evaluate_pointing_game(
        self,
        heatmap: np.ndarray,
        bboxes: List[dict]
    ) -> Tuple[bool, Tuple[int, int], float]:
        """
        Evaluate pointing game for a single sample
        
        Args:
            heatmap: Attribution heatmap (H, W)
            bboxes: List of bounding boxes [{'bbox': [x1, y1, x2, y2], 'class': int}]
            
        Returns:
            Tuple of (hit, max_point, mass_accuracy)
        """
        if len(bboxes) == 0:
            return False, (0, 0), 0.0
        
        # Pointing game
        hit, max_point = pointing_game(heatmap, bboxes, tolerance=self.tolerance)
        
        # Mass accuracy
        mass_acc = compute_mass_accuracy(heatmap, bboxes)
        
        return hit, max_point, mass_acc
    
    def evaluate_sample(
        self,
        heatmap: np.ndarray,
        bboxes: List[dict],
        class_idx: Optional[int] = None
    ) -> Dict[str, any]:
        """
        Evaluate clinical relevance for a single sample
        
        Args:
            heatmap: Attribution heatmap (H, W)
            bboxes: List of bounding boxes
            class_idx: Target class index (optional, for filtering bboxes)
            
        Returns:
            Dictionary with metrics
        """
        # Filter bboxes by class if specified
        if class_idx is not None:
            filtered_bboxes = [b for b in bboxes if b['class'] == class_idx]
        else:
            filtered_bboxes = bboxes
        
        if len(filtered_bboxes) == 0:
            return {
                'pointing_game': False,
                'max_point': (0, 0),
                'mass_accuracy': 0.0,
                'has_annotation': False
            }
        
        hit, max_point, mass_acc = self.evaluate_pointing_game(
            heatmap, filtered_bboxes
        )
        
        return {
            'pointing_game': hit,
            'max_point': max_point,
            'mass_accuracy': mass_acc,
            'has_annotation': True
        }
    
    def evaluate_dataset(
        self,
        heatmaps: np.ndarray,
        bboxes_list: List[List[dict]],
        class_indices: Optional[np.ndarray] = None
    ) -> Dict[str, any]:
        """
        Evaluate clinical relevance across dataset
        
        Args:
            heatmaps: Batch of heatmaps (N, H, W)
            bboxes_list: List of bbox lists for each sample
            class_indices: Target class indices (N,) - optional
            
        Returns:
            Dictionary with aggregated metrics
        """
        aggregator = MetricsAggregator()
        
        all_results = []
        num_with_annotations = 0
        
        iterator = tqdm(range(len(heatmaps)), desc="Evaluating clinical relevance") if self.verbose else range(len(heatmaps))
        
        for i in iterator:
            heatmap = heatmaps[i]
            bboxes = bboxes_list[i]
            class_idx = class_indices[i] if class_indices is not None else None
            
            results = self.evaluate_sample(heatmap, bboxes, class_idx)
            all_results.append(results)
            
            if results['has_annotation']:
                num_with_annotations += 1
                aggregator.add_sample(
                    pointing_game=1.0 if results['pointing_game'] else 0.0,
                    mass_accuracy=results['mass_accuracy']
                )
        
        # Compute statistics
        stats = aggregator.compute_statistics()
        
        # Compute overall localization accuracy
        loc_accuracy = compute_localization_accuracy(
            heatmaps.tolist() if isinstance(heatmaps, np.ndarray) else heatmaps,
            bboxes_list,
            tolerance=self.tolerance
        )
        
        return {
            'statistics': stats,
            'localization_accuracy': loc_accuracy,
            'num_with_annotations': num_with_annotations,
            'total_samples': len(heatmaps),
            'all_results': all_results,
            'raw_metrics': aggregator.get_raw_values()
        }
    
    def compute_iou(
        self,
        heatmap: np.ndarray,
        bbox: List[int],
        threshold: float = 0.5
    ) -> float:
        """
        Compute IoU between thresholded heatmap and bbox
        
        Args:
            heatmap: Attribution heatmap (H, W)
            bbox: Bounding box [x1, y1, x2, y2]
            threshold: Threshold for binarizing heatmap
            
        Returns:
            IoU score
        """
        # Binarize heatmap
        binary_heatmap = (heatmap > threshold).astype(float)
        
        # Create bbox mask
        bbox_mask = np.zeros_like(heatmap)
        x1, y1, x2, y2 = bbox
        bbox_mask[y1:y2, x1:x2] = 1.0
        
        # Compute IoU
        intersection = (binary_heatmap * bbox_mask).sum()
        union = ((binary_heatmap + bbox_mask) > 0).sum()
        
        if union == 0:
            return 0.0
        
        return intersection / union


def evaluate_clinical_relevance(
    heatmaps: np.ndarray,
    bboxes_list: List[List[dict]],
    class_indices: Optional[np.ndarray] = None,
    tolerance: int = 15,
    verbose: bool = True
) -> Dict[str, any]:
    """
    Convenience function to evaluate clinical relevance
    
    Args:
        heatmaps: Batch of heatmaps (N, H, W)
        bboxes_list: List of bbox lists
        class_indices: Target class indices
        tolerance: Tolerance for pointing game
        verbose: Print progress
        
    Returns:
        Evaluation results
    """
    evaluator = ClinicalRelevanceEvaluator(
        tolerance=tolerance,
        verbose=verbose
    )
    
    return evaluator.evaluate_dataset(heatmaps, bboxes_list, class_indices)


if __name__ == "__main__":
    # Test clinical relevance evaluation
    print("Testing Clinical Relevance Evaluation...")
    
    # Create synthetic data
    num_samples = 10
    heatmaps = np.random.rand(num_samples, 224, 224)
    
    # Normalize heatmaps
    for i in range(num_samples):
        heatmaps[i] = heatmaps[i] / heatmaps[i].max()
    
    # Create synthetic bounding boxes
    bboxes_list = []
    for i in range(num_samples):
        if i % 2 == 0:  # Half have annotations
            num_boxes = np.random.randint(1, 3)
            boxes = []
            for _ in range(num_boxes):
                x1 = np.random.randint(0, 150)
                y1 = np.random.randint(0, 150)
                w = np.random.randint(50, 100)
                h = np.random.randint(50, 100)
                boxes.append({
                    'bbox': [x1, y1, x1 + w, y1 + h],
                    'class': np.random.randint(0, 14)
                })
            bboxes_list.append(boxes)
        else:
            bboxes_list.append([])
    
    class_indices = np.random.randint(0, 14, size=num_samples)
    
    # Evaluate
    evaluator = ClinicalRelevanceEvaluator(tolerance=15, verbose=True)
    results = evaluator.evaluate_dataset(heatmaps, bboxes_list, class_indices)
    
    print("\nResults:")
    print(f"Samples with annotations: {results['num_with_annotations']}/{results['total_samples']}")
    print(f"Localization accuracy: {results['localization_accuracy']:.4f}")
    
    for key, value in results['statistics'].items():
        print(f"  {key}: {value:.4f}")
    
    print("\nClinical relevance evaluation test successful!")

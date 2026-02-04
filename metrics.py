"""
Metrics Module
Implements various metrics for XAI evaluation
"""

import numpy as np
import torch
from typing import Tuple, List, Optional
from scipy import stats
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import auc


def compute_deletion_curve(
    model: torch.nn.Module,
    image: torch.Tensor,
    heatmap: np.ndarray,
    class_idx: int,
    num_steps: int = 224,
    device: str = 'cuda'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute deletion curve by progressively removing important pixels
    
    Args:
        model: Classification model
        image: Input image (1, 3, H, W) or (3, H, W)
        heatmap: Attribution heatmap (H, W) in [0, 1]
        class_idx: Target class index
        num_steps: Number of deletion steps
        device: Device to use
        
    Returns:
        Tuple of (deletion_steps, prediction_scores)
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
    
    image = image.to(device)
    _, _, H, W = image.shape
    
    # Resize heatmap to image size if needed
    if heatmap.shape != (H, W):
        from scipy.ndimage import zoom
        zoom_factors = (H / heatmap.shape[0], W / heatmap.shape[1])
        heatmap = zoom(heatmap, zoom_factors, order=1)
    
    # Get pixel importance order (most important first)
    pixel_order = np.argsort(heatmap.flatten())[::-1]
    total_pixels = H * W
    
    # Compute deletion steps
    step_size = max(1, total_pixels // num_steps)
    deletion_points = []
    scores = []
    
    # Start with original prediction
    model.eval()
    with torch.no_grad():
        output = model(image)
        prob = torch.sigmoid(output[0, class_idx]).item()
    scores.append(prob)
    deletion_points.append(0.0)
    
    # Create mask
    mask = torch.ones_like(image)
    
    for step in range(1, num_steps + 1):
        # Calculate pixels to delete in this step
        pixels_to_delete = min(step * step_size, total_pixels)
        
        # Get pixel indices to delete
        delete_indices = pixel_order[:pixels_to_delete]
        
        # Convert flat indices to 2D coordinates
        rows = delete_indices // W
        cols = delete_indices % W
        
        # Update mask (set deleted pixels to 0)
        mask_np = mask[0, 0].cpu().numpy()
        mask_np[rows, cols] = 0
        mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
        
        # Apply mask and get prediction
        masked_image = image * mask
        
        with torch.no_grad():
            output = model(masked_image)
            prob = torch.sigmoid(output[0, class_idx]).item()
        
        scores.append(prob)
        deletion_points.append(pixels_to_delete / total_pixels)
    
    return np.array(deletion_points), np.array(scores)


def compute_insertion_curve(
    model: torch.nn.Module,
    image: torch.Tensor,
    heatmap: np.ndarray,
    class_idx: int,
    num_steps: int = 224,
    device: str = 'cuda'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute insertion curve by progressively adding important pixels
    
    Args:
        model: Classification model
        image: Input image (1, 3, H, W) or (3, H, W)
        heatmap: Attribution heatmap (H, W) in [0, 1]
        class_idx: Target class index
        num_steps: Number of insertion steps
        device: Device to use
        
    Returns:
        Tuple of (insertion_steps, prediction_scores)
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
    
    image = image.to(device)
    _, _, H, W = image.shape
    
    # Resize heatmap to image size if needed
    if heatmap.shape != (H, W):
        from scipy.ndimage import zoom
        zoom_factors = (H / heatmap.shape[0], W / heatmap.shape[1])
        heatmap = zoom(heatmap, zoom_factors, order=1)
    
    # Get pixel importance order (most important first)
    pixel_order = np.argsort(heatmap.flatten())[::-1]
    total_pixels = H * W
    
    # Compute insertion steps
    step_size = max(1, total_pixels // num_steps)
    insertion_points = []
    scores = []
    
    # Start with fully masked (black) image
    model.eval()
    masked_image = torch.zeros_like(image)
    
    with torch.no_grad():
        output = model(masked_image)
        prob = torch.sigmoid(output[0, class_idx]).item()
    scores.append(prob)
    insertion_points.append(0.0)
    
    # Create mask
    mask = torch.zeros_like(image)
    
    for step in range(1, num_steps + 1):
        # Calculate pixels to insert in this step
        pixels_to_insert = min(step * step_size, total_pixels)
        
        # Get pixel indices to insert
        insert_indices = pixel_order[:pixels_to_insert]
        
        # Convert flat indices to 2D coordinates
        rows = insert_indices // W
        cols = insert_indices % W
        
        # Update mask (set inserted pixels to 1)
        mask_np = mask[0, 0].cpu().numpy()
        mask_np[rows, cols] = 1
        mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1).to(device)
        
        # Apply mask and get prediction
        masked_image = image * mask
        
        with torch.no_grad():
            output = model(masked_image)
            prob = torch.sigmoid(output[0, class_idx]).item()
        
        scores.append(prob)
        insertion_points.append(pixels_to_insert / total_pixels)
    
    return np.array(insertion_points), np.array(scores)


def compute_auc_score(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute Area Under Curve
    
    Args:
        x: X coordinates
        y: Y coordinates
        
    Returns:
        AUC score
    """
    return auc(x, y)


def compute_sparsity(heatmap: np.ndarray, threshold: float = 0.5) -> float:
    """
    Compute sparsity metric (percentage of pixels above threshold)
    
    Args:
        heatmap: Attribution heatmap (H, W) in [0, 1]
        threshold: Threshold value
        
    Returns:
        Sparsity score (lower is more sparse/focused)
    """
    return (heatmap > threshold).sum() / heatmap.size


def compute_gini_coefficient(heatmap: np.ndarray) -> float:
    """
    Compute Gini coefficient as alternative sparsity measure
    Higher Gini = more concentrated (better)
    
    Args:
        heatmap: Attribution heatmap (H, W) in [0, 1]
        
    Returns:
        Gini coefficient [0, 1]
    """
    flattened = heatmap.flatten()
    flattened = np.sort(flattened)
    n = len(flattened)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * flattened)) / (n * np.sum(flattened)) - (n + 1) / n


def compute_stability(
    heatmap1: np.ndarray,
    heatmap2: np.ndarray,
    metric: str = 'ssim'
) -> float:
    """
    Compute stability between two heatmaps
    
    Args:
        heatmap1: First heatmap (H, W)
        heatmap2: Second heatmap (H, W)
        metric: Similarity metric ('ssim', 'spearman', 'pearson', 'mse')
        
    Returns:
        Stability score (higher is better)
    """
    if metric == 'ssim':
        # Structural Similarity Index
        score, _ = ssim(heatmap1, heatmap2, full=True, data_range=1.0)
        return score
    
    elif metric == 'spearman':
        # Spearman correlation
        corr, _ = stats.spearmanr(heatmap1.flatten(), heatmap2.flatten())
        return corr if not np.isnan(corr) else 0.0
    
    elif metric == 'pearson':
        # Pearson correlation
        corr, _ = stats.pearsonr(heatmap1.flatten(), heatmap2.flatten())
        return corr if not np.isnan(corr) else 0.0
    
    elif metric == 'mse':
        # Mean Squared Error (inverted so higher is better)
        mse = np.mean((heatmap1 - heatmap2) ** 2)
        return 1.0 / (1.0 + mse)
    
    else:
        raise ValueError(f"Unknown metric: {metric}")


def pointing_game(
    heatmap: np.ndarray,
    bboxes: List[dict],
    tolerance: int = 15
) -> Tuple[bool, Tuple[int, int]]:
    """
    Pointing game: Check if max attribution point falls in ground truth bbox
    
    Args:
        heatmap: Attribution heatmap (H, W)
        bboxes: List of bounding boxes [{'bbox': [x1, y1, x2, y2], 'class': int}]
        tolerance: Tolerance in pixels around bbox boundary
        
    Returns:
        Tuple of (hit: bool, max_point: (y, x))
    """
    # Find maximum point
    max_idx = np.argmax(heatmap)
    max_y, max_x = np.unravel_index(max_idx, heatmap.shape)
    
    # Check if point falls in any bbox
    hit = False
    for bbox_dict in bboxes:
        bbox = bbox_dict['bbox']  # [x1, y1, x2, y2]
        
        # Add tolerance
        x1 = max(0, bbox[0] - tolerance)
        y1 = max(0, bbox[1] - tolerance)
        x2 = min(heatmap.shape[1], bbox[2] + tolerance)
        y2 = min(heatmap.shape[0], bbox[3] + tolerance)
        
        if x1 <= max_x <= x2 and y1 <= max_y <= y2:
            hit = True
            break
    
    return hit, (max_y, max_x)


def compute_localization_accuracy(
    heatmaps: List[np.ndarray],
    bboxes_list: List[List[dict]],
    tolerance: int = 15
) -> float:
    """
    Compute localization accuracy across multiple samples
    
    Args:
        heatmaps: List of heatmaps
        bboxes_list: List of bbox lists
        tolerance: Tolerance in pixels
        
    Returns:
        Accuracy score [0, 1]
    """
    hits = 0
    total = 0
    
    for heatmap, bboxes in zip(heatmaps, bboxes_list):
        if len(bboxes) > 0:  # Only evaluate if bbox available
            hit, _ = pointing_game(heatmap, bboxes, tolerance)
            if hit:
                hits += 1
            total += 1
    
    return hits / total if total > 0 else 0.0


def compute_mass_accuracy(
    heatmap: np.ndarray,
    bboxes: List[dict],
    threshold: float = 0.5
) -> float:
    """
    Compute mass accuracy: percentage of attribution mass inside bboxes
    
    Args:
        heatmap: Attribution heatmap (H, W) in [0, 1]
        bboxes: List of bounding boxes
        threshold: Threshold for binarization
        
    Returns:
        Mass accuracy score [0, 1]
    """
    if len(bboxes) == 0:
        return 0.0
    
    # Create mask for all bboxes
    mask = np.zeros_like(heatmap, dtype=bool)
    for bbox_dict in bboxes:
        bbox = bbox_dict['bbox']  # [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox
        # Ensure bbox is within bounds
        x1 = max(0, min(x1, heatmap.shape[1] - 1))
        y1 = max(0, min(y1, heatmap.shape[0] - 1))
        x2 = max(0, min(x2, heatmap.shape[1]))
        y2 = max(0, min(y2, heatmap.shape[0]))
        mask[y1:y2, x1:x2] = True
    
    # Compute mass inside vs outside
    total_mass = heatmap.sum()
    if total_mass == 0:
        return 0.0
    
    inside_mass = heatmap[mask].sum()
    return inside_mass / total_mass


class MetricsAggregator:
    """
    Aggregates metrics across multiple samples
    """
    
    def __init__(self):
        self.metrics = {
            'deletion_auc': [],
            'insertion_auc': [],
            'sparsity': [],
            'gini': [],
            'stability_ssim': [],
            'stability_spearman': [],
            'pointing_game': [],
            'mass_accuracy': [],
        }
    
    def add_sample(self, **kwargs):
        """Add metrics for a single sample"""
        for key, value in kwargs.items():
            if key in self.metrics:
                self.metrics[key].append(value)
    
    def compute_statistics(self) -> dict:
        """Compute mean and std for all metrics"""
        stats = {}
        for key, values in self.metrics.items():
            if len(values) > 0:
                stats[f'{key}_mean'] = np.mean(values)
                stats[f'{key}_std'] = np.std(values)
                stats[f'{key}_median'] = np.median(values)
            else:
                stats[f'{key}_mean'] = 0.0
                stats[f'{key}_std'] = 0.0
                stats[f'{key}_median'] = 0.0
        return stats
    
    def get_raw_values(self) -> dict:
        """Get raw metric values"""
        return self.metrics


if __name__ == "__main__":
    # Test metrics
    print("Testing Metrics Module...")
    
    # Create synthetic data
    heatmap1 = np.random.rand(224, 224)
    heatmap1 = heatmap1 / heatmap1.max()
    
    heatmap2 = heatmap1 + np.random.randn(224, 224) * 0.1
    heatmap2 = np.clip(heatmap2, 0, 1)
    
    # Test sparsity
    sparsity = compute_sparsity(heatmap1, threshold=0.5)
    print(f"Sparsity: {sparsity:.3f}")
    
    # Test Gini coefficient
    gini = compute_gini_coefficient(heatmap1)
    print(f"Gini coefficient: {gini:.3f}")
    
    # Test stability
    stability_ssim = compute_stability(heatmap1, heatmap2, metric='ssim')
    stability_spearman = compute_stability(heatmap1, heatmap2, metric='spearman')
    print(f"Stability (SSIM): {stability_ssim:.3f}")
    print(f"Stability (Spearman): {stability_spearman:.3f}")
    
    # Test pointing game
    bboxes = [{'bbox': [50, 50, 150, 150], 'class': 0}]
    hit, max_point = pointing_game(heatmap1, bboxes)
    print(f"Pointing game: {'Hit' if hit else 'Miss'} at {max_point}")
    
    # Test mass accuracy
    mass_acc = compute_mass_accuracy(heatmap1, bboxes)
    print(f"Mass accuracy: {mass_acc:.3f}")
    
    # Test aggregator
    aggregator = MetricsAggregator()
    aggregator.add_sample(
        deletion_auc=0.5,
        insertion_auc=0.7,
        sparsity=0.3,
        pointing_game=1.0
    )
    aggregator.add_sample(
        deletion_auc=0.6,
        insertion_auc=0.8,
        sparsity=0.4,
        pointing_game=0.0
    )
    
    stats = aggregator.compute_statistics()
    print("\nAggregated Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value:.3f}")
    
    print("\nMetrics test successful!")

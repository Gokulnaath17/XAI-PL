"""
Visualization Module
Creates publication-quality plots and figures
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import os
from matplotlib.patches import Rectangle

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 10


def plot_heatmap_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    title: str = "",
    colormap: str = 'jet',
    alpha: float = 0.5,
    save_path: Optional[str] = None
):
    """
    Plot heatmap overlaid on image
    
    Args:
        image: Original image (H, W, 3) or (3, H, W)
        heatmap: Attribution heatmap (H, W)
        title: Plot title
        colormap: Colormap for heatmap
        alpha: Transparency of overlay
        save_path: Path to save figure
    """
    # Normalize image
    if image.shape[0] == 3:  # (3, H, W)
        image = np.transpose(image, (1, 2, 0))
    
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    # Ensure grayscale if needed
    if image.shape[-1] == 1:
        image = np.squeeze(image)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image, cmap='gray' if len(image.shape) == 2 else None)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # Heatmap
    im = axes[1].imshow(heatmap, cmap=colormap, vmin=0, vmax=1)
    axes[1].set_title("Attribution Heatmap")
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    
    # Overlay
    axes[2].imshow(image, cmap='gray' if len(image.shape) == 2 else None)
    axes[2].imshow(heatmap, cmap=colormap, alpha=alpha, vmin=0, vmax=1)
    axes[2].set_title("Overlay")
    axes[2].axis('off')
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_heatmap_with_bbox(
    image: np.ndarray,
    heatmap: np.ndarray,
    bboxes: List[dict],
    max_point: Optional[Tuple[int, int]] = None,
    title: str = "",
    save_path: Optional[str] = None
):
    """
    Plot heatmap with bounding boxes
    
    Args:
        image: Original image
        heatmap: Attribution heatmap
        bboxes: List of bounding boxes
        max_point: Maximum attribution point (y, x)
        title: Plot title
        save_path: Path to save figure
    """
    # Normalize image
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Show image
    ax.imshow(image, cmap='gray' if len(image.shape) == 2 else None)
    
    # Overlay heatmap
    ax.imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    
    # Draw bounding boxes
    for bbox_dict in bboxes:
        bbox = bbox_dict['bbox']  # [x1, y1, x2, y2]
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        
        rect = Rectangle(
            (x1, y1), width, height,
            linewidth=2, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)
    
    # Mark maximum point
    if max_point is not None:
        ax.plot(max_point[1], max_point[0], 'r*', markersize=15, markeredgecolor='white')
    
    ax.set_title(title)
    ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_deletion_insertion_curves(
    deletion_curves: List[Tuple[np.ndarray, np.ndarray]],
    insertion_curves: List[Tuple[np.ndarray, np.ndarray]],
    method_names: List[str],
    title: str = "Faithfulness: Deletion and Insertion Curves",
    save_path: Optional[str] = None
):
    """
    Plot deletion and insertion curves for multiple methods
    
    Args:
        deletion_curves: List of (x, y) tuples for deletion curves
        insertion_curves: List of (x, y) tuples for insertion curves
        method_names: Names of XAI methods
        title: Plot title
        save_path: Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(method_names)))
    
    # Deletion curves
    for i, (method_name, (x, y)) in enumerate(zip(method_names, deletion_curves)):
        ax1.plot(x, y, label=method_name, color=colors[i], linewidth=2)
    
    ax1.set_xlabel("Fraction of Pixels Deleted", fontsize=12)
    ax1.set_ylabel("Prediction Score", fontsize=12)
    ax1.set_title("Deletion Test (Lower AUC = Better)", fontsize=13, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # Insertion curves
    for i, (method_name, (x, y)) in enumerate(zip(method_names, insertion_curves)):
        ax2.plot(x, y, label=method_name, color=colors[i], linewidth=2)
    
    ax2.set_xlabel("Fraction of Pixels Inserted", fontsize=12)
    ax2.set_ylabel("Prediction Score", fontsize=12)
    ax2.set_title("Insertion Test (Higher AUC = Better)", fontsize=13, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    if title:
        fig.suptitle(title, fontsize=15, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    metrics_to_plot: List[str],
    title: str = "XAI Methods Comparison",
    save_path: Optional[str] = None
):
    """
    Plot bar chart comparing metrics across methods
    
    Args:
        metrics_dict: Dictionary {method_name: {metric_name: value}}
        metrics_to_plot: List of metric names to plot
        title: Plot title
        save_path: Path to save figure
    """
    method_names = list(metrics_dict.keys())
    num_metrics = len(metrics_to_plot)
    
    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 6))
    if num_metrics == 1:
        axes = [axes]
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(method_names)))
    
    for idx, metric in enumerate(metrics_to_plot):
        values = [metrics_dict[method].get(metric, 0) for method in method_names]
        
        axes[idx].bar(range(len(method_names)), values, color=colors)
        axes[idx].set_xticks(range(len(method_names)))
        axes[idx].set_xticklabels(method_names, rotation=45, ha='right')
        axes[idx].set_ylabel("Score", fontsize=11)
        axes[idx].set_title(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_sanity_check_results(
    sanity_results: Dict[str, Dict[str, float]],
    randomization_modes: List[str],
    title: str = "Sanity Check: Model Randomization",
    save_path: Optional[str] = None
):
    """
    Plot sanity check results
    
    Args:
        sanity_results: Dictionary {method_name: {mode: similarity}}
        randomization_modes: List of randomization modes
        title: Plot title
        save_path: Path to save figure
    """
    method_names = list(sanity_results.keys())
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    x = np.arange(len(method_names))
    width = 0.25
    colors = ['#ff9999', '#66b3ff', '#99ff99']
    
    for i, mode in enumerate(randomization_modes):
        values = [sanity_results[method].get(f'similarity_{mode}_mean', 0) 
                  for method in method_names]
        stds = [sanity_results[method].get(f'similarity_{mode}_std', 0) 
                for method in method_names]
        
        ax.bar(x + i * width, values, width, label=mode, 
               color=colors[i % len(colors)], yerr=stds, capsize=5)
    
    ax.set_xlabel("XAI Method", fontsize=12)
    ax.set_ylabel("Similarity to Original (Lower = Better)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(method_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add threshold line
    ax.axhline(y=0.5, color='r', linestyle='--', linewidth=1, label='Threshold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_results_table(
    results_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None
) -> str:
    """
    Create formatted results table
    
    Args:
        results_dict: Dictionary {method_name: {metric_name: value}}
        save_path: Path to save table as text file
        
    Returns:
        Formatted table string
    """
    # Get all unique metrics
    all_metrics = set()
    for metrics in results_dict.values():
        all_metrics.update(metrics.keys())
    
    metrics_list = sorted(list(all_metrics))
    method_names = list(results_dict.keys())
    
    # Create header
    header = f"{'Method':<20}"
    for metric in metrics_list:
        header += f"{metric:<20}"
    
    # Create separator
    separator = "-" * len(header)
    
    # Create rows
    rows = []
    for method in method_names:
        row = f"{method:<20}"
        for metric in metrics_list:
            value = results_dict[method].get(metric, 0.0)
            row += f"{value:<20.4f}"
        rows.append(row)
    
    # Combine
    table = f"{header}\n{separator}\n" + "\n".join(rows)
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(table)
    
    return table


def visualize_sample_explanations(
    images: np.ndarray,
    heatmaps_dict: Dict[str, np.ndarray],
    sample_indices: List[int],
    class_names: List[str],
    class_indices: np.ndarray,
    save_dir: str
):
    """
    Visualize explanations for sample images
    
    Args:
        images: Array of images (N, 3, H, W)
        heatmaps_dict: Dictionary {method_name: heatmaps_array}
        sample_indices: Indices of samples to visualize
        class_names: List of class names
        class_indices: Target class for each sample
        save_dir: Directory to save visualizations
    """
    os.makedirs(save_dir, exist_ok=True)
    
    method_names = list(heatmaps_dict.keys())
    
    for idx in sample_indices:
        image = images[idx]
        class_idx = class_indices[idx]
        class_name = class_names[class_idx]
        
        # Create figure
        fig, axes = plt.subplots(2, len(method_names) + 1, 
                                figsize=(5 * (len(method_names) + 1), 10))
        
        # Show original image in first column
        img_display = np.transpose(image, (1, 2, 0))
        if img_display.max() <= 1.0:
            img_display = (img_display * 255).astype(np.uint8)
        
        axes[0, 0].imshow(img_display, cmap='gray' if len(img_display.shape) == 2 else None)
        axes[0, 0].set_title(f"Original\nClass: {class_name}", fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[1, 0].axis('off')
        
        # Show heatmaps for each method
        for col, method_name in enumerate(method_names, start=1):
            heatmap = heatmaps_dict[method_name][idx]
            
            # Heatmap only
            im = axes[0, col].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
            axes[0, col].set_title(f"{method_name}\nHeatmap", fontweight='bold')
            axes[0, col].axis('off')
            plt.colorbar(im, ax=axes[0, col], fraction=0.046)
            
            # Overlay
            axes[1, col].imshow(img_display, cmap='gray' if len(img_display.shape) == 2 else None)
            axes[1, col].imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            axes[1, col].set_title(f"{method_name}\nOverlay", fontweight='bold')
            axes[1, col].axis('off')
        
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"sample_{idx}_explanations.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visualization: {save_path}")


if __name__ == "__main__":
    # Test visualization functions
    print("Testing Visualization Module...")
    
    # Create synthetic data
    image = np.random.rand(3, 224, 224)
    heatmap = np.random.rand(224, 224)
    heatmap = heatmap / heatmap.max()
    
    # Test heatmap overlay
    plot_heatmap_overlay(image, heatmap, title="Test Visualization")
    print("✓ Heatmap overlay test passed")
    
    # Test metrics comparison
    metrics_dict = {
        'GradCAM': {'deletion_auc': 0.45, 'insertion_auc': 0.78, 'sparsity': 0.32},
        'GradCAM++': {'deletion_auc': 0.42, 'insertion_auc': 0.82, 'sparsity': 0.28},
        'ScoreCAM': {'deletion_auc': 0.48, 'insertion_auc': 0.75, 'sparsity': 0.35},
    }
    
    plot_metrics_comparison(
        metrics_dict,
        ['deletion_auc', 'insertion_auc', 'sparsity'],
        title="Test Metrics Comparison"
    )
    print("✓ Metrics comparison test passed")
    
    # Test table creation
    table = create_results_table(metrics_dict)
    print("\nSample Results Table:")
    print(table)
    
    print("\nVisualization module test successful!")

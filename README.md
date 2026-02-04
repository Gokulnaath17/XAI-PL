# XAI Evaluation Pipeline for Chest X-Ray Models

A research-grade evaluation framework for explainable AI (XAI) methods applied to chest X-ray disease classification models.

## Overview

This pipeline provides comprehensive evaluation of XAI methods across four critical dimensions:

1. **Faithfulness**: How well do explanations reflect the model's decision-making?
2. **Clinical Relevance**: Do explanations localize disease regions correctly?
3. **Explanation Quality**: Are explanations sparse, focused, and stable?
4. **Sanity Checks**: Do explanations depend on learned model parameters?

## Features

- **Multiple XAI Methods**: Grad-CAM, Grad-CAM++, Score-CAM, Integrated Gradients
- **Comprehensive Metrics**: Deletion/Insertion AUC, Localization Accuracy, Sparsity, Stability
- **Model Randomization Tests**: Validates that explanations depend on learned parameters
- **Publication-Ready Visualizations**: Automated generation of figures and tables
- **Modular Architecture**: Easy to extend with new methods or metrics
- **GPU Accelerated**: Efficient evaluation on large datasets

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

```bash
# Clone repository
cd xai_pipeline

# Install dependencies
pip install -r requirements.txt --break-system-packages

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

## Quick Start

### Basic Usage

```python
from run_experiments import main

# Run complete pipeline with default settings
main()
```

### Configuration

Edit `configs/config.py` to customize:

- Dataset paths and preprocessing
- Model architecture and checkpoint
- XAI methods to evaluate
- Evaluation parameters
- Visualization settings

### Example Configuration

```python
# configs/config.py

DATA_CONFIG = {
    'dataset': 'chestxray14',
    'image_size': (224, 224),
    'batch_size': 16,
}

MODEL_CONFIG = {
    'architecture': 'densenet121',
    'num_classes': 14,
    'checkpoint_path': 'path/to/checkpoint.pth',  # Optional
}

XAI_METHODS = [
    'gradcam',
    'gradcam++',
    'integrated_gradients',
    'score_cam',
]
```

## Pipeline Architecture

```
project_root/
│
├── configs/
│   └── config.py              # Configuration settings
│
├── data.py                    # Data loading and preprocessing
├── model.py                   # Model definitions and utilities
├── xai_methods.py             # XAI method implementations
│
├── metrics.py                 # Metric calculations
├── evaluation_faithfulness.py # Deletion/insertion tests
├── evaluation_clinical.py     # Localization tests
├── evaluation_quality.py      # Sparsity/stability tests
├── sanity_checks.py          # Model randomization tests
│
├── visualization.py           # Plotting and visualization
├── run_experiments.py        # Main orchestrator
│
└── results/                  # Output directory
    └── experiment_YYYYMMDD_HHMMSS/
        ├── results_summary.csv
        ├── detailed_results.json
        ├── results_table.txt
        ├── config.json
        └── visualizations/
            ├── deletion_insertion_curves.png
            ├── metrics_comparison.png
            ├── sanity_checks.png
            └── sample_*_explanations.png
```

## Evaluation Metrics

### 1. Faithfulness (Deletion & Insertion)

**Deletion Test**: Progressively remove important pixels
- **Metric**: AUC (lower is better)
- **Interpretation**: Fast drop = faithful explanation

**Insertion Test**: Progressively add important pixels
- **Metric**: AUC (higher is better)
- **Interpretation**: Fast rise = faithful explanation

### 2. Clinical Relevance

**Pointing Game**: Does max attribution fall in disease region?
- **Metric**: Localization accuracy
- **Requires**: Bounding box annotations

**Mass Accuracy**: Percentage of attribution inside disease regions
- **Metric**: Mass accuracy [0, 1]

### 3. Explanation Quality

**Sparsity**: Are explanations focused or diffuse?
- **Metrics**: Threshold-based sparsity, Gini coefficient
- **Interpretation**: Lower sparsity = more focused

**Stability**: Robustness to input perturbations
- **Metrics**: SSIM, Spearman correlation
- **Interpretation**: Higher = more stable

### 4. Sanity Checks

**Model Randomization**: Do explanations change with random weights?
- **Modes**: All layers, last block, last layer
- **Metric**: Similarity to original explanation
- **Interpretation**: Lower similarity = method depends on learned parameters

## Extending the Pipeline

### Adding a New XAI Method

```python
# In xai_methods.py

class NewXAIMethod(XAIMethod):
    def __init__(self, model, device='cuda'):
        super().__init__(model, device)
        # Initialize your method
    
    def generate_heatmap(self, image, class_idx):
        # Implement heatmap generation
        heatmap = ...  # Your implementation
        return self.normalize_heatmap(heatmap)

# Register in factory
# In XAIMethodFactory.create_method():
elif method_name == 'newmethod':
    return NewXAIMethod(model, device)
```

### Adding a New Metric

```python
# In metrics.py

def compute_new_metric(heatmap, ...):
    """
    Compute your new metric
    
    Args:
        heatmap: Attribution heatmap
        
    Returns:
        Metric value
    """
    # Your implementation
    return metric_value
```

## Using Real Datasets

### ChestX-ray14

```python
# Download dataset from NIH
# https://nihcc.app.box.com/v/ChestXray-NIHCC

# Update config.py
DATA_CONFIG = {
    'dataset': 'chestxray14',
    'data_dir': '/path/to/ChestXray14/',
    ...
}

# Load metadata
from data import load_chestxray14_metadata
metadata_df, bbox_annotations = load_chestxray14_metadata(data_dir)

# Create dataset
from data import ChestXrayDataset
dataset = ChestXrayDataset(
    data_dir=data_dir,
    image_list=metadata_df['Image Index'].tolist(),
    labels=labels_array,
    bbox_annotations=bbox_annotations,
    transform=transform
)
```

### CheXpert

```python
# Similar process for CheXpert dataset
# Adapt data loading functions in data.py
```

## Custom Model Integration

```python
# Use your trained model
from model import load_model

model = load_model(
    checkpoint_path='path/to/your/checkpoint.pth',
    num_classes=14,
    architecture='densenet121',
    device='cuda'
)

# Or use a custom architecture
from model import ChestXrayClassifier

class CustomModel(ChestXrayClassifier):
    def __init__(self, num_classes):
        # Your custom architecture
        pass

model = CustomModel(num_classes=14)
```

## Output Interpretation

### Results Summary Table

| Method | Deletion_AUC ↓ | Insertion_AUC ↑ | Localization ↑ | Sparsity | Gini ↑ |
|--------|----------------|-----------------|----------------|----------|--------|
| GradCAM | 0.45 | 0.78 | 0.82 | 0.32 | 0.68 |
| GradCAM++ | 0.42 | 0.82 | 0.85 | 0.28 | 0.72 |
| ScoreCAM | 0.48 | 0.75 | 0.79 | 0.35 | 0.65 |

**Interpretation**:
- ↓ = Lower is better
- ↑ = Higher is better
- Best method: Lowest Deletion AUC, Highest Insertion AUC, Highest Localization

## Testing

Run module tests:

```bash
# Test individual modules
python data.py
python model.py
python xai_methods.py
python metrics.py
python evaluation_faithfulness.py
python evaluation_clinical.py
python evaluation_quality.py
python sanity_checks.py
python visualization.py

# Run full pipeline test
python test_pipeline.py
```

## Performance Optimization

### For Large Datasets

```python
# In config.py
EXPERIMENT_CONFIG = {
    'test_subset_size': 1000,  # Limit samples
}

EVAL_CONFIG = {
    'deletion_steps': 50,  # Reduce from 224
    'insertion_steps': 50,
    'stability_samples': 3,  # Reduce from 5
}
```

### GPU Memory Management

```python
# Use smaller batch sizes
DATA_CONFIG = {
    'batch_size': 8,
}

# Clear cache between methods
torch.cuda.empty_cache()
```

## Citation

If you use this pipeline in your research, please cite:

```bibtex
@software{xai_chestxray_pipeline,
  title={XAI Evaluation Pipeline for Chest X-Ray Models},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/xai-pipeline}
}
```

## License

MIT License - See LICENSE file for details

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Troubleshooting

### Common Issues

**Issue**: CUDA out of memory
```python
# Solution: Reduce batch size or image size
DATA_CONFIG['batch_size'] = 4
DATA_CONFIG['image_size'] = (192, 192)
```

**Issue**: Captum not installed
```bash
pip install captum --break-system-packages
```

**Issue**: Slow evaluation
```python
# Solution: Reduce number of steps
EVAL_CONFIG['deletion_steps'] = 50
EVAL_CONFIG['stability_samples'] = 3
```

## Contact

For questions or issues, please open a GitHub issue or contact [your email].

## Acknowledgments

- NIH ChestX-ray14 dataset
- PyTorch and Captum libraries
- Research community contributions

## References

1. Grad-CAM: Selvaraju et al. (2017)
2. Grad-CAM++: Chattopadhay et al. (2018)
3. Score-CAM: Wang et al. (2020)
4. Integrated Gradients: Sundararajan et al. (2017)
5. Sanity Checks: Adebayo et al. (2018)

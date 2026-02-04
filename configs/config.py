"""
Configuration file for XAI Evaluation Pipeline
"""

import os

# ============================================================================
# PATHS
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')

# ============================================================================
# DATA CONFIGURATION
# ============================================================================
DATA_CONFIG = {
    'dataset': 'chestxray14',  # or 'chexpert'
    'image_size': (224, 224),
    'num_channels': 3,
    'batch_size': 16,
    'num_workers': 4,
    'normalize_mean': [0.485, 0.456, 0.406],
    'normalize_std': [0.229, 0.224, 0.225],
    'use_bbox': True,  # Whether to use bounding box annotations
}

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================
MODEL_CONFIG = {
    'architecture': 'densenet121',
    'num_classes': 14,  # ChestX-ray14 has 14 disease classes
    'pretrained': True,
    'checkpoint_path': None,  # Path to custom checkpoint if needed
}

# Disease classes for ChestX-ray14
DISEASE_CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]

# ============================================================================
# XAI METHODS CONFIGURATION
# ============================================================================
XAI_METHODS = [
    'gradcam',
    'gradcam++',
    'integrated_gradients',
    'score_cam',
]

XAI_CONFIG = {
    'target_layer': 'features.denseblock4',  # For DenseNet121
    'ig_steps': 50,  # Steps for Integrated Gradients
    'ig_baseline': 'black',  # or 'white', 'gaussian'
}

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================
EVAL_CONFIG = {
    # Faithfulness
    'deletion_steps': 224,  # Number of steps for deletion/insertion
    'insertion_steps': 224,
    'mask_batch_size': 16,  # Batch size for masking operations
    
    # Clinical Relevance
    'pointing_game_threshold': 0.0,  # Threshold for pointing game (0 = max point)
    
    # Explanation Quality
    'sparsity_threshold': 0.5,  # Threshold for sparsity metric
    'stability_noise_std': 0.1,  # Gaussian noise std for stability test
    'stability_samples': 5,  # Number of noisy samples for stability
    
    # Sanity Checks
    'randomization_layers': ['all', 'last_block', 'last_layer'],
    'randomization_trials': 3,
}

# ============================================================================
# EXPERIMENT CONFIGURATION
# ============================================================================
EXPERIMENT_CONFIG = {
    'test_subset_size': None,  # None = use full test set, or specify number
    'random_seed': 42,
    'device': 'cuda',  # 'cuda' or 'cpu'
    'visualize_samples': 10,  # Number of samples to visualize
    'save_heatmaps': True,
    'verbose': True,
}

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================
VIS_CONFIG = {
    'figure_size': (15, 10),
    'dpi': 150,
    'colormap': 'jet',
    'save_format': 'png',
}

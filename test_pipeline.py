"""
Test Pipeline Script
Validates all components with minimal dataset
"""

import os
import sys
import torch
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("="*80)
print("XAI PIPELINE VALIDATION TEST")
print("="*80)

# Test 1: Configuration
print("\n[1/10] Testing configuration...")
try:
    from configs.config import *
    print("[OK] Configuration loaded successfully")
    print(f"  - Data config: {list(DATA_CONFIG.keys())}")
    print(f"  - Model config: {list(MODEL_CONFIG.keys())}")
    print(f"  - XAI methods: {XAI_METHODS}")
except Exception as e:
    print(f"[FAIL] Configuration failed: {e}")
    sys.exit(1)

# Test 2: Data Pipeline
print("\n[2/10] Testing data pipeline...")
try:
    from data import SyntheticChestXrayDataset, get_transforms, get_dataloader
    
    transform = get_transforms(image_size=(224, 224))
    dataset = SyntheticChestXrayDataset(
        num_samples=5,
        num_classes=14,
        transform=transform,
        with_bbox=True
    )
    dataloader = get_dataloader(dataset, batch_size=2, shuffle=False, num_workers=0)
    
    batch = next(iter(dataloader))
    assert batch['image'].shape == (2, 3, 224, 224), "Image shape mismatch"
    assert batch['label'].shape == (2, 14), "Label shape mismatch"
    
    print("[OK] Data pipeline working")
    print(f"  - Dataset size: {len(dataset)}")
    print(f"  - Batch image shape: {batch['image'].shape}")
except Exception as e:
    print(f"[FAIL] Data pipeline failed: {e}")
    sys.exit(1)

# Test 3: Model
print("\n[3/10] Testing model...")
try:
    from model import ChestXrayClassifier, get_target_layer
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ChestXrayClassifier(num_classes=14, architecture='densenet121', pretrained=True)
    model = model.to(device)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    
    assert output.shape == (1, 14), "Output shape mismatch"
    
    target_layer = get_target_layer(model)
    assert target_layer is not None, "Target layer not found"
    
    print("[OK] Model working")
    print(f"  - Architecture: {model.architecture}")
    print(f"  - Device: {device}")
    print(f"  - Output shape: {output.shape}")
except Exception as e:
    print(f"[FAIL] Model failed: {e}")
    sys.exit(1)

# Test 4: XAI Methods
print("\n[4/10] Testing XAI methods...")
try:
    from xai_methods import generate_heatmap
    
    methods_tested = []
    for method_name in ['gradcam', 'gradcam++', 'scorecam']:
        heatmap = generate_heatmap(
            method_name,
            model,
            dummy_input,
            class_idx=0,
            target_layer=target_layer,
            device=device
        )
        assert heatmap.shape == (224, 224), f"{method_name} heatmap shape mismatch"
        assert heatmap.min() >= 0 and heatmap.max() <= 1, f"{method_name} heatmap not normalized"
        methods_tested.append(method_name)
    
    print("[OK] XAI methods working")
    print(f"  - Methods tested: {methods_tested}")
except Exception as e:
    print(f"[FAIL] XAI methods failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Metrics
print("\n[5/10] Testing metrics...")
try:
    from metrics import (
        compute_sparsity,
        compute_gini_coefficient,
        compute_stability,
        pointing_game,
        compute_mass_accuracy
    )
    
    test_heatmap = np.random.rand(224, 224)
    test_heatmap = test_heatmap / test_heatmap.max()
    
    sparsity = compute_sparsity(test_heatmap, threshold=0.5)
    gini = compute_gini_coefficient(test_heatmap)
    stability = compute_stability(test_heatmap, test_heatmap * 0.9, metric='ssim')
    
    test_bboxes = [{'bbox': [50, 50, 150, 150], 'class': 0}]
    hit, max_point = pointing_game(test_heatmap, test_bboxes)
    mass_acc = compute_mass_accuracy(test_heatmap, test_bboxes)
    
    assert 0 <= sparsity <= 1, "Sparsity out of range"
    assert 0 <= gini <= 1, "Gini out of range"
    assert 0 <= stability <= 1, "Stability out of range"
    assert isinstance(hit, bool), "Pointing game result not boolean"
    assert 0 <= mass_acc <= 1, "Mass accuracy out of range"
    
    print("[OK] Metrics working")
    print(f"  - Sparsity: {sparsity:.3f}")
    print(f"  - Gini: {gini:.3f}")
    print(f"  - Stability: {stability:.3f}")
except Exception as e:
    print(f"[FAIL] Metrics failed: {e}")
    sys.exit(1)

# Test 6: Faithfulness Evaluation
print("\n[6/10] Testing faithfulness evaluation...")
try:
    from evaluation_faithfulness import FaithfulnessEvaluator
    
    evaluator = FaithfulnessEvaluator(
        model=model,
        device=device,
        num_steps=20,  # Use fewer steps for testing
        verbose=False
    )
    
    test_images = torch.randn(2, 3, 224, 224).to(device)
    test_heatmaps = np.random.rand(2, 224, 224)
    test_classes = np.array([0, 1])
    
    results = evaluator.evaluate_dataset(test_images, test_heatmaps, test_classes)
    
    assert 'statistics' in results, "Missing statistics"
    assert 'deletion_auc_mean' in results['statistics'], "Missing deletion AUC"
    assert 'insertion_auc_mean' in results['statistics'], "Missing insertion AUC"
    
    print("[OK] Faithfulness evaluation working")
    print(f"  - Deletion AUC: {results['statistics']['deletion_auc_mean']:.3f}")
    print(f"  - Insertion AUC: {results['statistics']['insertion_auc_mean']:.3f}")
except Exception as e:
    print(f"[FAIL] Faithfulness evaluation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 7: Clinical Relevance Evaluation
print("\n[7/10] Testing clinical relevance evaluation...")
try:
    from evaluation_clinical import ClinicalRelevanceEvaluator
    
    evaluator = ClinicalRelevanceEvaluator(tolerance=15, verbose=False)
    
    test_heatmaps = np.random.rand(3, 224, 224)
    test_bboxes = [
        [{'bbox': [50, 50, 150, 150], 'class': 0}],
        [{'bbox': [60, 60, 140, 140], 'class': 1}],
        []  # No bbox
    ]
    test_classes = np.array([0, 1, 2])
    
    results = evaluator.evaluate_dataset(test_heatmaps, test_bboxes, test_classes)
    
    assert 'localization_accuracy' in results, "Missing localization accuracy"
    assert 'num_with_annotations' in results, "Missing annotation count"
    
    print("[OK] Clinical relevance evaluation working")
    print(f"  - Localization accuracy: {results['localization_accuracy']:.3f}")
    print(f"  - Samples with annotations: {results['num_with_annotations']}")
except Exception as e:
    print(f"[FAIL] Clinical relevance evaluation failed: {e}")
    sys.exit(1)

# Test 8: Quality Evaluation
print("\n[8/10] Testing quality evaluation...")
try:
    from evaluation_quality import QualityEvaluator
    
    evaluator = QualityEvaluator(
        sparsity_threshold=0.5,
        verbose=False
    )
    
    test_heatmaps = np.random.rand(3, 224, 224)
    
    results = evaluator.evaluate_dataset(test_heatmaps, evaluate_stability=False)
    
    assert 'statistics' in results, "Missing statistics"
    assert 'sparsity_mean' in results['statistics'], "Missing sparsity"
    assert 'gini_mean' in results['statistics'], "Missing Gini"
    
    print("[OK] Quality evaluation working")
    print(f"  - Sparsity: {results['statistics']['sparsity_mean']:.3f}")
    print(f"  - Gini: {results['statistics']['gini_mean']:.3f}")
except Exception as e:
    print(f"[FAIL] Quality evaluation failed: {e}")
    sys.exit(1)

# Test 9: Sanity Checks
print("\n[9/10] Testing sanity checks...")
try:
    from sanity_checks import SanityChecker
    
    checker = SanityChecker(
        model=model,
        device=device,
        randomization_modes=['last_layer'],
        num_trials=1,  # Use only 1 trial for speed
        verbose=False
    )
    
    test_images = torch.randn(2, 3, 224, 224).to(device)
    test_classes = np.array([0, 1])
    
    def dummy_generator(model, image, class_idx):
        return np.random.rand(224, 224)
    
    results = checker.evaluate_dataset(test_images, test_classes, dummy_generator)
    
    assert 'statistics' in results, "Missing statistics"
    
    print("[OK] Sanity checks working")
    for key, value in results['statistics'].items():
        print(f"  - {key}: {value:.3f}")
except Exception as e:
    print(f"[FAIL] Sanity checks failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 10: Visualization
print("\n[10/10] Testing visualization...")
try:
    from visualization import (
        plot_heatmap_overlay,
        plot_metrics_comparison,
        create_results_table
    )
    
    test_image = np.random.rand(3, 224, 224)
    test_heatmap = np.random.rand(224, 224)
    
    # Test heatmap overlay (don't show, just create)
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    
    import matplotlib.pyplot as plt
    plot_heatmap_overlay(test_image, test_heatmap, save_path='/tmp/test_overlay.png')
    plt.close('all')
    
    # Test metrics comparison
    metrics_dict = {
        'Method1': {'metric1': 0.5, 'metric2': 0.7},
        'Method2': {'metric1': 0.6, 'metric2': 0.8}
    }
    plot_metrics_comparison(metrics_dict, ['metric1', 'metric2'], save_path='/tmp/test_metrics.png')
    plt.close('all')
    
    # Test table creation
    table = create_results_table(metrics_dict)
    assert len(table) > 0, "Empty table"
    
    print("[OK] Visualization working")
    print("  - Generated test plots")
except Exception as e:
    print(f"[FAIL] Visualization failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Final Summary
print("\n" + "="*80)
print("VALIDATION COMPLETE - ALL TESTS PASSED [OK]")
print("="*80)
print("\nPipeline is ready to run!")
print("\nTo run full experiment:")
print("  python run_experiments.py")
print("\nTo customize settings:")
print("  Edit configs/config.py")
print("="*80)

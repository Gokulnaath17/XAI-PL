"""
Main Experiment Orchestrator
Runs complete XAI evaluation pipeline
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional
import json
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import modules
from configs.config import *
from data import SyntheticChestXrayDataset, get_transforms, get_dataloader
from model import ChestXrayClassifier, get_target_layer, load_model
from xai_methods import XAIMethodFactory, generate_heatmap
from evaluation_faithfulness import FaithfulnessEvaluator
from evaluation_clinical import ClinicalRelevanceEvaluator
from evaluation_quality import QualityEvaluator
from sanity_checks import SanityChecker
from visualization import (
    plot_deletion_insertion_curves,
    plot_metrics_comparison,
    plot_sanity_check_results,
    create_results_table,
    visualize_sample_explanations
)


class XAIExperimentPipeline:
    """
    Complete XAI evaluation pipeline
    """
    
    def __init__(
        self,
        model: ChestXrayClassifier,
        dataset,
        xai_methods: List[str],
        device: str = 'cuda',
        results_dir: str = './results',
        config: Optional[dict] = None
    ):
        """
        Args:
            model: Classification model
            dataset: Test dataset
            xai_methods: List of XAI method names
            device: Device to use
            results_dir: Directory to save results
            config: Configuration dictionary
        """
        self.model = model
        self.dataset = dataset
        self.xai_methods = xai_methods
        self.device = device
        self.results_dir = results_dir
        self.config = config or {}
        
        # Create results directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_dir = os.path.join(results_dir, f'experiment_{timestamp}')
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(os.path.join(self.experiment_dir, 'visualizations'), exist_ok=True)
        
        # Initialize evaluators
        self.faithfulness_evaluator = FaithfulnessEvaluator(
            model=model,
            device=device,
            num_steps=self.config.get('deletion_steps', 224),
            verbose=True
        )
        
        self.clinical_evaluator = ClinicalRelevanceEvaluator(
            tolerance=self.config.get('pointing_game_threshold', 15),
            verbose=True
        )
        
        self.quality_evaluator = QualityEvaluator(
            sparsity_threshold=self.config.get('sparsity_threshold', 0.5),
            stability_noise_std=self.config.get('stability_noise_std', 0.1),
            stability_samples=self.config.get('stability_samples', 5),
            verbose=True
        )
        
        self.sanity_checker = SanityChecker(
            model=model,
            device=device,
            randomization_modes=self.config.get('randomization_layers', ['all', 'last_layer']),
            num_trials=self.config.get('randomization_trials', 3),
            verbose=True
        )
        
        # Get target layer
        self.target_layer = get_target_layer(model)
        
        print(f"Experiment directory: {self.experiment_dir}")
    
    def generate_all_heatmaps(self) -> Dict[str, np.ndarray]:
        """
        Generate heatmaps for all methods and samples
        
        Returns:
            Dictionary {method_name: heatmaps_array (N, H, W)}
        """
        print("\n" + "="*80)
        print("STAGE 1: Generating Heatmaps")
        print("="*80)
        
        heatmaps_dict = {method: [] for method in self.xai_methods}
        images_list = []
        labels_list = []
        bboxes_list = []
        class_indices_list = []
        
        dataloader = get_dataloader(self.dataset, batch_size=1, shuffle=False, num_workers=0)
        
        for batch in tqdm(dataloader, desc="Generating heatmaps"):
            image = batch['image']
            label = batch['label']
            bboxes = batch['bboxes'][0]  # List for single sample
            
            images_list.append(image[0].cpu().numpy())
            labels_list.append(label[0].cpu().numpy())
            bboxes_list.append(bboxes)
            
            # Get target class (use highest probability class or first positive)
            target_class = torch.argmax(label[0]).item()
            class_indices_list.append(target_class)
            
            # Generate heatmap for each method
            for method_name in self.xai_methods:
                try:
                    heatmap = generate_heatmap(
                        method_name,
                        self.model,
                        image,
                        target_class,
                        target_layer=self.target_layer,
                        device=self.device
                    )
                    heatmaps_dict[method_name].append(heatmap)
                except Exception as e:
                    print(f"Error generating heatmap for {method_name}: {e}")
                    # Add empty heatmap as fallback
                    heatmaps_dict[method_name].append(np.zeros((224, 224)))
        
        # Convert to numpy arrays
        for method_name in self.xai_methods:
            heatmaps_dict[method_name] = np.array(heatmaps_dict[method_name])
        
        images_array = np.array(images_list)
        labels_array = np.array(labels_list)
        class_indices_array = np.array(class_indices_list)
        
        print(f"Generated heatmaps for {len(images_list)} samples")
        
        return {
            'heatmaps': heatmaps_dict,
            'images': images_array,
            'labels': labels_array,
            'bboxes': bboxes_list,
            'class_indices': class_indices_array
        }
    
    def evaluate_faithfulness(
        self,
        data: Dict
    ) -> Dict[str, Dict]:
        """Evaluate faithfulness for all methods"""
        print("\n" + "="*80)
        print("STAGE 2: Evaluating Faithfulness")
        print("="*80)
        
        results = {}
        
        for method_name in self.xai_methods:
            print(f"\nEvaluating {method_name}...")
            
            method_results = self.faithfulness_evaluator.evaluate_dataset(
                torch.from_numpy(data['images']).float().to(self.device),
                data['heatmaps'][method_name],
                data['class_indices']
            )
            
            results[method_name] = method_results
            
            print(f"  Deletion AUC: {method_results['statistics']['deletion_auc_mean']:.4f} ± {method_results['statistics']['deletion_auc_std']:.4f}")
            print(f"  Insertion AUC: {method_results['statistics']['insertion_auc_mean']:.4f} ± {method_results['statistics']['insertion_auc_std']:.4f}")
        
        return results
    
    def evaluate_clinical_relevance(
        self,
        data: Dict
    ) -> Dict[str, Dict]:
        """Evaluate clinical relevance for all methods"""
        print("\n" + "="*80)
        print("STAGE 3: Evaluating Clinical Relevance")
        print("="*80)
        
        results = {}
        
        for method_name in self.xai_methods:
            print(f"\nEvaluating {method_name}...")
            
            method_results = self.clinical_evaluator.evaluate_dataset(
                data['heatmaps'][method_name],
                data['bboxes'],
                data['class_indices']
            )
            
            results[method_name] = method_results
            
            print(f"  Localization Accuracy: {method_results['localization_accuracy']:.4f}")
            print(f"  Samples with annotations: {method_results['num_with_annotations']}/{method_results['total_samples']}")
        
        return results
    
    def evaluate_quality(
        self,
        data: Dict
    ) -> Dict[str, Dict]:
        """Evaluate explanation quality for all methods"""
        print("\n" + "="*80)
        print("STAGE 4: Evaluating Explanation Quality")
        print("="*80)
        
        results = {}
        
        for method_name in self.xai_methods:
            print(f"\nEvaluating {method_name}...")
            
            method_results = self.quality_evaluator.evaluate_dataset(
                data['heatmaps'][method_name],
                evaluate_stability=False  # Stability is computationally expensive
            )
            
            results[method_name] = method_results
            
            print(f"  Sparsity: {method_results['statistics']['sparsity_mean']:.4f}")
            print(f"  Gini Coefficient: {method_results['statistics']['gini_mean']:.4f}")
        
        return results
    
    def run_sanity_checks(
        self,
        data: Dict
    ) -> Dict[str, Dict]:
        """Run sanity checks for all methods"""
        print("\n" + "="*80)
        print("STAGE 5: Running Sanity Checks")
        print("="*80)
        
        results = {}
        
        # Subsample for sanity checks (computationally expensive)
        num_samples = min(10, len(data['images']))
        sample_indices = np.random.choice(len(data['images']), num_samples, replace=False)
        
        for method_name in self.xai_methods:
            print(f"\nTesting {method_name}...")
            
            # Create heatmap generator for this method
            def heatmap_generator(model, image, class_idx):
                return generate_heatmap(
                    method_name,
                    model,
                    image,
                    class_idx,
                    target_layer=get_target_layer(model),
                    device=self.device
                )
            
            method_results = self.sanity_checker.evaluate_dataset(
                torch.from_numpy(data['images'][sample_indices]).float().to(self.device),
                data['class_indices'][sample_indices],
                heatmap_generator
            )
            
            results[method_name] = method_results
            
            # Print results
            for mode in self.sanity_checker.randomization_modes:
                key = f'similarity_{mode}_mean'
                if key in method_results['statistics']:
                    print(f"  {mode}: {method_results['statistics'][key]:.4f}")
        
        return results
    
    def aggregate_results(
        self,
        faithfulness_results: Dict,
        clinical_results: Dict,
        quality_results: Dict,
        sanity_results: Dict
    ) -> pd.DataFrame:
        """Aggregate all results into a summary table"""
        print("\n" + "="*80)
        print("STAGE 6: Aggregating Results")
        print("="*80)
        
        rows = []
        
        for method_name in self.xai_methods:
            row = {'Method': method_name}
            
            # Faithfulness
            if method_name in faithfulness_results:
                stats = faithfulness_results[method_name]['statistics']
                row['Deletion_AUC'] = stats.get('deletion_auc_mean', 0)
                row['Insertion_AUC'] = stats.get('insertion_auc_mean', 0)
            
            # Clinical relevance
            if method_name in clinical_results:
                row['Localization_Acc'] = clinical_results[method_name]['localization_accuracy']
                stats = clinical_results[method_name]['statistics']
                row['Mass_Accuracy'] = stats.get('mass_accuracy_mean', 0)
            
            # Quality
            if method_name in quality_results:
                stats = quality_results[method_name]['statistics']
                row['Sparsity'] = stats.get('sparsity_mean', 0)
                row['Gini'] = stats.get('gini_mean', 0)
            
            # Sanity checks
            if method_name in sanity_results:
                stats = sanity_results[method_name]['statistics']
                for mode in self.sanity_checker.randomization_modes:
                    key = f'similarity_{mode}_mean'
                    if key in stats:
                        row[f'Randomization_{mode}'] = stats[key]
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        return df
    
    def create_visualizations(
        self,
        data: Dict,
        faithfulness_results: Dict,
        clinical_results: Dict,
        quality_results: Dict,
        sanity_results: Dict
    ):
        """Create all visualizations"""
        print("\n" + "="*80)
        print("STAGE 7: Creating Visualizations")
        print("="*80)
        
        viz_dir = os.path.join(self.experiment_dir, 'visualizations')
        
        # 1. Deletion/Insertion curves
        print("Creating deletion/insertion curves...")
        
        # Average curves across samples
        avg_deletion_curves = []
        avg_insertion_curves = []
        
        for method_name in self.xai_methods:
            curves = faithfulness_results[method_name]['deletion_curves']
            # Average y values across samples
            all_y = [c[1] for c in curves]
            avg_y = np.mean(all_y, axis=0)
            x = curves[0][0]  # Same x for all
            avg_deletion_curves.append((x, avg_y))
            
            curves = faithfulness_results[method_name]['insertion_curves']
            all_y = [c[1] for c in curves]
            avg_y = np.mean(all_y, axis=0)
            x = curves[0][0]
            avg_insertion_curves.append((x, avg_y))
        
        plot_deletion_insertion_curves(
            avg_deletion_curves,
            avg_insertion_curves,
            self.xai_methods,
            save_path=os.path.join(viz_dir, 'deletion_insertion_curves.png')
        )
        
        # 2. Metrics comparison
        print("Creating metrics comparison...")
        metrics_dict = {}
        
        for method_name in self.xai_methods:
            metrics_dict[method_name] = {
                'Deletion AUC': faithfulness_results[method_name]['statistics']['deletion_auc_mean'],
                'Insertion AUC': faithfulness_results[method_name]['statistics']['insertion_auc_mean'],
                'Localization': clinical_results[method_name]['localization_accuracy'],
                'Sparsity': quality_results[method_name]['statistics']['sparsity_mean'],
            }
        
        plot_metrics_comparison(
            metrics_dict,
            list(metrics_dict[self.xai_methods[0]].keys()),
            save_path=os.path.join(viz_dir, 'metrics_comparison.png')
        )
        
        # 3. Sanity check results
        print("Creating sanity check visualizations...")
        sanity_dict = {}
        
        for method_name in self.xai_methods:
            sanity_dict[method_name] = sanity_results[method_name]['statistics']
        
        plot_sanity_check_results(
            sanity_dict,
            self.sanity_checker.randomization_modes,
            save_path=os.path.join(viz_dir, 'sanity_checks.png')
        )
        
        # 4. Sample explanations
        print("Creating sample explanations...")
        num_viz_samples = min(5, len(data['images']))
        sample_indices = np.random.choice(len(data['images']), num_viz_samples, replace=False)
        
        visualize_sample_explanations(
            data['images'],
            data['heatmaps'],
            sample_indices.tolist(),
            DISEASE_CLASSES,
            data['class_indices'],
            viz_dir
        )
        
        print(f"All visualizations saved to {viz_dir}")
    
    def save_results(
        self,
        results_df: pd.DataFrame,
        all_results: Dict
    ):
        """Save all results"""
        print("\n" + "="*80)
        print("STAGE 8: Saving Results")
        print("="*80)
        
        # Save summary table
        csv_path = os.path.join(self.experiment_dir, 'results_summary.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"Saved summary table: {csv_path}")
        
        # Save detailed results
        json_path = os.path.join(self.experiment_dir, 'detailed_results.json')
        
        # Convert numpy arrays to lists for JSON serialization
        def convert_for_json(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        json_results = convert_for_json(all_results)
        
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        print(f"Saved detailed results: {json_path}")
        
        # Create text table
        table_path = os.path.join(self.experiment_dir, 'results_table.txt')
        table_dict = results_df.set_index('Method').to_dict('index')
        table_str = create_results_table(table_dict, save_path=table_path)
        print(f"\nResults Table:\n{table_str}")
        
        # Save config
        config_path = os.path.join(self.experiment_dir, 'config.json')
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)
        print(f"Saved configuration: {config_path}")
    
    def run(self):
        """Run complete pipeline"""
        print("\n" + "="*80)
        print("STARTING XAI EVALUATION PIPELINE")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"XAI Methods: {self.xai_methods}")
        print(f"Dataset size: {len(self.dataset)}")
        
        # Generate heatmaps
        data = self.generate_all_heatmaps()
        
        # Run evaluations
        faithfulness_results = self.evaluate_faithfulness(data)
        clinical_results = self.evaluate_clinical_relevance(data)
        quality_results = self.evaluate_quality(data)
        sanity_results = self.run_sanity_checks(data)
        
        # Aggregate results
        results_df = self.aggregate_results(
            faithfulness_results,
            clinical_results,
            quality_results,
            sanity_results
        )
        
        # Create visualizations
        self.create_visualizations(
            data,
            faithfulness_results,
            clinical_results,
            quality_results,
            sanity_results
        )
        
        # Save everything
        all_results = {
            'faithfulness': faithfulness_results,
            'clinical': clinical_results,
            'quality': quality_results,
            'sanity': sanity_results
        }
        
        self.save_results(results_df, all_results)
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETE!")
        print("="*80)
        print(f"Results saved to: {self.experiment_dir}")
        
        return results_df, all_results


def main():
    """Main entry point"""
    # Set random seeds
    torch.manual_seed(EXPERIMENT_CONFIG['random_seed'])
    np.random.seed(EXPERIMENT_CONFIG['random_seed'])
    
    # Setup device
    device = EXPERIMENT_CONFIG['device']
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    model = load_model(
        checkpoint_path=MODEL_CONFIG.get('checkpoint_path'),
        num_classes=MODEL_CONFIG['num_classes'],
        architecture=MODEL_CONFIG['architecture'],
        device=device
    )
    
    # Create dataset
    print("Creating dataset...")
    transform = get_transforms(
        image_size=DATA_CONFIG['image_size'],
        normalize_mean=DATA_CONFIG['normalize_mean'],
        normalize_std=DATA_CONFIG['normalize_std']
    )
    
    # Use synthetic dataset for demonstration
    dataset = SyntheticChestXrayDataset(
        num_samples=EXPERIMENT_CONFIG.get('test_subset_size', 50),
        num_classes=MODEL_CONFIG['num_classes'],
        image_size=DATA_CONFIG['image_size'],
        transform=transform,
        with_bbox=DATA_CONFIG['use_bbox']
    )
    
    # Create pipeline
    print("Initializing pipeline...")
    pipeline = XAIExperimentPipeline(
        model=model,
        dataset=dataset,
        xai_methods=XAI_METHODS,
        device=device,
        results_dir=RESULTS_DIR,
        config=EVAL_CONFIG
    )
    
    # Run pipeline
    results_df, all_results = pipeline.run()
    
    print("\n=== FINAL RESULTS ===")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
